import numpy as np
import tvm
from tvm import relax
from tvm.ir.module import IRModule
from tvm.script import relax as R
from tvm.script import tirx as T


@tvm.script.ir_module(check_well_formed=False)
class MyModuleMatmul:
    @T.prim_func(s_tir=True)
    def main(A: T.Buffer((1024, 1024), "float32"),
             B: T.Buffer((1024, 1024), "float32"),
             C: T.Buffer((1024, 1024), "float32")) -> None:
        T.func_attr({"global_symbol": "main", "tirx.noalias": True})
        for i, j, k in T.grid(1024, 1024, 1024):
            with T.sblock("C"):
                vi, vj, vk = T.axis.remap("SSR", [i, j, k])
                with T.init():
                    C[vi, vj] = 0.0
                C[vi, vj] = C[vi, vj] + A[vi, vk] * B[vk, vj]


BLOCK_M, BLOCK_N, TILE_K = 16, 16, 16

sch = tvm.s_tir.Schedule(MyModuleMatmul)

# 使用 block/thread 并行，每个 thread 计算一个输出
block_C = sch.get_sblock('C')
i, j, k = sch.get_loops(block_C)
i0, i1 = sch.split(loop=i, factors=[None, BLOCK_M])
j0, j1 = sch.split(loop=j, factors=[None, BLOCK_N])
k0, k1 = sch.split(loop=k, factors=[None, TILE_K])
sch.reorder(i0, j0, i1, j1, k0, k1)
sch.bind(i0, 'blockIdx.y')
sch.bind(j0, 'blockIdx.x')
sch.bind(i1, 'threadIdx.y')
sch.bind(j1, 'threadIdx.x')

# 将 A/B 读取转为 shared
# 写完 cache_read，会自动给函数最开始插入 A_shared = T.sblock_alloc_buffer 申请一个和 block_C 第一个读 Buffer 相同的 shared 内存
# 同时插入多层 for 循环，实现将数据从 A copy 到 A_shared 的部分，用一个 A_shared Block 描述
# 同时将 block_C 中对 A 的使用，替换为对 A_shared。
# cache_read 函数返回的是一个 Block 对象（同 block_C）
# 同理对 B_shared。
A_shared = sch.cache_read(block_C, 0, 'shared')
B_shared = sch.cache_read(block_C, 1, 'shared')

# 转移搬运位置
# 将 A/B shared 的 for ax0, ax1 in T.grid(1024, 1024)。插入到 k0 的循环下
sch.compute_at(A_shared, k0)
sch.compute_at(B_shared, k0)

# 此时 A_shared 的训练很深：i0, j0, i1, j1, k0, ax0、ax1，最后两个将是 ax0 和 ax1。
# 帮顶 ax0 为 threadIdx.y，ax1 为 threadIdx.x
# 这里的循环不会发生，直接会被替换为 threadIdx.x/y 的变量，而不是真的做循环。
A_ax0, A_ax1 = sch.get_loops(A_shared)[-2:]
sch.bind(A_ax0, 'threadIdx.y')
sch.bind(A_ax1, 'threadIdx.x')

B_ax0, B_ax1 = sch.get_loops(B_shared)[-2:]
sch.bind(B_ax0, 'threadIdx.y')
sch.bind(B_ax1, 'threadIdx.x')

sch.mod.show()

"""
@I.ir_module
class Module:
    @T.prim_func(s_tir=True)
    def main(A: T.Buffer((1024, 1024), "float32"), B: T.Buffer((1024, 1024), "float32"), C: T.Buffer((1024, 1024), "float32")):
        T.func_attr({"tirx.noalias": True})
        # with T.sblock("root"):
        A_shared = T.sblock_alloc_buffer((1024, 1024), scope="shared")
        B_shared = T.sblock_alloc_buffer((1024, 1024), scope="shared")
        for i_0 in T.thread_binding(64, thread="blockIdx.y"):
            for j_0 in T.thread_binding(64, thread="blockIdx.x"):
                for i_1 in T.thread_binding(16, thread="threadIdx.y"):
                    for j_1 in T.thread_binding(16, thread="threadIdx.x"):
                        for k_0 in range(64):
                            for ax0 in T.thread_binding(16, thread="threadIdx.y"):
                                for ax1 in T.thread_binding(16, thread="threadIdx.x"):
                                    with T.sblock("A_shared"):
                                        v0 = T.axis.spatial(1024, i_0 * 16 + ax0)
                                        v1 = T.axis.spatial(1024, k_0 * 16 + ax1)
                                        T.reads(A[v0, v1])
                                        T.writes(A_shared[v0, v1])
                                        A_shared[v0, v1] = A[v0, v1]
                            for ax0 in T.thread_binding(16, thread="threadIdx.y"):
                                for ax1 in T.thread_binding(16, thread="threadIdx.x"):
                                    with T.sblock("B_shared"):
                                        v0 = T.axis.spatial(1024, k_0 * 16 + ax0)
                                        v1 = T.axis.spatial(1024, j_0 * 16 + ax1)
                                        T.reads(B[v0, v1])
                                        T.writes(B_shared[v0, v1])
                                        B_shared[v0, v1] = B[v0, v1]
                            for k_1 in range(16):
                                with T.sblock("C"):
                                    vi = T.axis.spatial(1024, i_0 * 16 + i_1)
                                    vj = T.axis.spatial(1024, j_0 * 16 + j_1)
                                    vk = T.axis.reduce(1024, k_0 * 16 + k_1)
                                    T.reads(A_shared[vi, vk], B_shared[vk, vj])
                                    T.writes(C[vi, vj])
                                    with T.init():
                                        C[vi, vj] = T.float32(0.0)
                                    C[vi, vj] = C[vi, vj] + A_shared[vi, vk] * B_shared[vk, vj]
"""