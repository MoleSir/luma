use super::*;
use crate::ir::tir::{BlockBuilder, DType, FunctionBuilder, grid};

fn gemm() -> Function {
    let mut func_builder = FunctionBuilder::new("main");
    let a = func_builder.param_tensor("A", [128, 128], DType::F32);
    let b = func_builder.param_tensor("B", [128, 128], DType::F32);
    let c = func_builder.param_output("C", [128, 128], DType::F32);

    let body = grid([("i", 128), ("j", 128), ("k", 128)], |[i, j, k]| {
        let mut builder = BlockBuilder::new();
        let vi = builder.spatial_axis("vi", 128, i);
        let vj = builder.spatial_axis("vj", 128, j);
        let vk = builder.reduce_axis("vk", 128, k);
        builder.init(c.store([&vi, &vj], 0.0f32)).body(c.store([&vi, &vj], a.load([&vi, &vk]) * b.load([&vk, &vj])));
        builder.build("C").unwrap()
    });

    func_builder.build(body)
}

#[test]
fn arena_plumbing_works() {
    let mut schedule = Schedule::new(gemm()).unwrap();

    let c = schedule.get_block("C").unwrap();
    let loops = schedule.get_loops(&c).unwrap();
    assert_eq!(loops.len(), 3);
    let i = loops[0].clone();
    assert_eq!(schedule.get_loop_extent(&i).unwrap(), 128);
    assert_eq!(schedule.get_loop_kind(&i).unwrap(), ForKind::Serial);

    schedule.parallel(&i).unwrap();
    assert_eq!(schedule.get_loop_kind(&i).unwrap(), ForKind::Parallel);

    // Round-trip through the tree representation keeps working.
    let func = schedule.function().expect("");
    assert!(func.to_string().contains("with T.block(\"C\")"));
}

#[test]
fn split_gemm_i() {
    let mut schedule = Schedule::new(gemm()).unwrap();
    let c = schedule.get_block("C").unwrap();
    let i = schedule.get_loops(&c).unwrap()[0].clone();

    let (io, ii) = schedule.split(&i, 32).unwrap();
    assert_eq!(schedule.get_loop_extent(&io).unwrap(), 4);
    assert_eq!(schedule.get_loop_extent(&ii).unwrap(), 32);
    assert!(schedule.get_loop_kind(&i).is_err());

    let loops = schedule.get_loops(&c).unwrap();
    assert_eq!(loops.len(), 4);
    assert_eq!(loops[0].name(), "i_0");
    assert_eq!(loops[1].name(), "i_1");

    let text = schedule.function().unwrap().to_string();
    assert!(text.contains("for i_0 in T.serial(4):"), "{text}");
    assert!(text.contains("for i_1 in T.serial(32):"), "{text}");
    assert!(text.contains("i_0 * 32 + i_1"), "{text}");
}

#[test]
fn reorder_gemm_i_k_j() {
    let mut schedule = Schedule::new(gemm()).unwrap();
    let c = schedule.get_block("C").unwrap();
    let loops = schedule.get_loops(&c).unwrap(); // [i, j, k]

    schedule.reorder(&c, &[loops[0].clone(), loops[2].clone(), loops[1].clone()]).unwrap();

    let names: Vec<_> = schedule.get_loops(&c).unwrap().iter().map(|lop| lop.name().to_string()).collect();
    assert_eq!(names, vec!["i", "k", "j"]);

    let text = schedule.function().unwrap().to_string();
    let i = text.find("for i in").unwrap();
    let k = text.find("for k in").unwrap();
    let j = text.find("for j in").unwrap();
    assert!(i < k && k < j, "{text}");
}

#[test]
fn reorder_rejects_invalid_order() {
    let mut schedule = Schedule::new(gemm()).unwrap();
    let c = schedule.get_block("C").unwrap();
    let loops = schedule.get_loops(&c).unwrap();

    // 少一个 loop
    assert!(schedule.reorder(&c, &[loops[0].clone(), loops[1].clone()]).is_err());
    // 重复 loop
    assert!(schedule.reorder(&c, &[loops[0].clone(), loops[0].clone(), loops[2].clone()]).is_err());

    // 失败后 IR 仍然完整
    assert_eq!(schedule.get_loops(&c).unwrap().len(), 3);
}

#[test]
fn fuse_gemm_i_j() {
    let mut schedule = Schedule::new(gemm()).unwrap();
    let c = schedule.get_block("C").unwrap();
    let loops = schedule.get_loops(&c).unwrap();
    let (i, j) = (loops[0].clone(), loops[1].clone());

    let ij = schedule.fuse(&[i.clone(), j.clone()]).unwrap();
    assert_eq!(schedule.get_loop_extent(&ij).unwrap(), 16384);
    assert_eq!(schedule.get_loop_kind(&ij).unwrap(), ForKind::Serial);
    assert!(schedule.get_loop_kind(&i).is_err());
    assert!(schedule.get_loop_kind(&j).is_err());

    let names: Vec<_> = schedule.get_loops(&c).unwrap().iter().map(|lop| lop.name().to_string()).collect();
    assert_eq!(names, vec!["i_fused", "k"]);

    let text = schedule.function().unwrap().to_string();
    assert!(text.contains("for i_fused in T.serial(16384):"), "{text}");
    assert!(text.contains("vi = T.axis.spatial(128, i_fused // 128)"), "{text}");
    assert!(text.contains("vj = T.axis.spatial(128, i_fused % 128)"), "{text}");
}

#[test]
fn fuse_rejects_invalid_chain() {
    let mut schedule = Schedule::new(gemm()).unwrap();
    let c = schedule.get_block("C").unwrap();
    let loops = schedule.get_loops(&c).unwrap();

    // 少于两个 loop
    assert!(schedule.fuse(&loops[0..1]).is_err());
    // 顺序反了
    assert!(schedule.fuse(&[loops[1].clone(), loops[0].clone()]).is_err());
}

#[test]
fn compute_at_ancestor_is_noop() {
    let mut schedule = Schedule::new(gemm()).unwrap();
    let c = schedule.get_block("C").unwrap();
    let loops = schedule.get_loops(&c).unwrap();
    let (i, j, k) = (loops[0].clone(), loops[1].clone(), loops[2].clone());
    let ids: Vec<_> = loops.iter().map(|lop| lop.id()).collect();

    schedule.compute_at(&c, &j).unwrap();

    assert_eq!(schedule.get_loops(&c).unwrap().iter().map(|lop| lop.id()).collect::<Vec<_>>(), ids);
    assert!(schedule.get_loop_kind(&i).is_ok());
    assert!(schedule.get_loop_kind(&j).is_ok());
    assert!(schedule.get_loop_kind(&k).is_ok());

    let text = schedule.function().unwrap().to_string();
    assert!(text.contains("for k in T.serial(128):"), "{text}");
    assert!(text.contains("vk = T.axis.reduce(128, k)"), "{text}");
}

#[test]
fn block_reads_and_writes() {
    let schedule = Schedule::new(gemm()).unwrap();
    let c = schedule.get_block("C").unwrap();

    let reads = schedule.block_reads(&c).unwrap();
    let writes = schedule.block_writes(&c).unwrap();
    let names = |ids: &[BufferId]| ids.iter().map(|id| schedule.get_buffer(*id).unwrap().name.to_string()).collect::<Vec<_>>();

    assert_eq!(names(&reads), vec!["A", "B"]);
    assert_eq!(names(&writes), vec!["C"]);
}

#[test]
fn cache_read_creates_copy_and_rewrites_loads() {
    let mut schedule = Schedule::new(gemm()).unwrap();
    let c = schedule.get_block("C").unwrap();

    let a_shared = schedule.cache_read(&c, 0, BufferKind::Shared).unwrap();

    let names: Vec<_> = schedule.get_loops(&a_shared).unwrap().iter().map(|lop| lop.name().to_string()).collect();
    assert_eq!(names, vec!["ax0", "ax1"]);
    assert!(schedule.blocks().iter().any(|block| block.name() == "A_shared"));

    let text = schedule.function().unwrap().to_string();
    assert!(text.contains("with T.block(\"A_shared\")"), "{text}");
    assert!(text.contains("A_shared[v0, v1] = A[v0, v1]"), "{text}");
    assert!(text.contains("A_shared[vi, vk] * B[vk, vj]"), "{text}");
    assert!(!text.contains("C[vi, vj] = A[vi, vk]"), "{text}");
}

#[test]
fn compute_at_moves_cache_copy_under_loop() {
    let mut schedule = Schedule::new(gemm()).unwrap();
    let c = schedule.get_block("C").unwrap();
    let loops = schedule.get_loops(&c).unwrap();
    let k = loops[2].clone();

    let a_shared = schedule.cache_read(&c, 0, BufferKind::Shared).unwrap();
    schedule.compute_at(&a_shared, &k).unwrap();

    // A[i, k] is needed once per k iteration, so no copy loops are needed.
    let names: Vec<_> = schedule.get_loops(&a_shared).unwrap().iter().map(|lop| lop.name().to_string()).collect();
    assert_eq!(names, vec!["i", "j", "k"]);

    let body = schedule.as_for(k.id()).unwrap().body;
    assert!(matches!(
        schedule.graph.node(body).map(|node| node.stmt()),
        Some(arena::Stmt::Seq(children)) if children.len() == 2
    ));

    let text = schedule.function().unwrap().to_string();
    let copy = text.find("with T.block(\"A_shared\")").unwrap();
    let compute = text.find("with T.block(\"C\")").unwrap();
    assert!(copy < compute, "{text}");
    assert!(text.contains("v0 = T.axis.spatial(128, i)"), "{text}");
    assert!(text.contains("v1 = T.axis.spatial(128, k)"), "{text}");
}

#[test]
fn cache_read_region_inference_uses_target_loop() {
    let mut schedule = Schedule::new(gemm()).unwrap();
    let c = schedule.get_block("C").unwrap();
    let loops = schedule.get_loops(&c).unwrap();
    let (i, j, k) = (loops[0].clone(), loops[1].clone(), loops[2].clone());

    let (i0, i1) = schedule.split(&i, 16).unwrap();
    let (j0, j1) = schedule.split(&j, 16).unwrap();
    let (k0, k1) = schedule.split(&k, 16).unwrap();
    schedule.reorder(&c, &[i0.clone(), j0.clone(), i1.clone(), j1.clone(), k0.clone(), k1.clone()]).unwrap();
    schedule.bind(&i1, ForBind::ThreadIdxY).unwrap();
    schedule.bind(&j1, ForBind::ThreadIdxX).unwrap();

    let a_shared = schedule.cache_read(&c, 0, BufferKind::Shared).unwrap();
    schedule.compute_at(&a_shared, &k0).unwrap();
    let b_shared = schedule.cache_read(&c, 1, BufferKind::Shared).unwrap();
    schedule.compute_at(&b_shared, &k0).unwrap();

    let loops = schedule.get_loops(&a_shared).unwrap();
    let names: Vec<_> = loops.iter().map(|lop| lop.name().to_string()).collect();
    assert_eq!(names, vec!["i_0", "j_0", "i_1", "j_1", "k_0", "ax0", "ax1"]);
    assert_eq!(schedule.get_loop_extent(&loops[loops.len() - 2]).unwrap(), 16);
    assert_eq!(schedule.get_loop_extent(&loops[loops.len() - 1]).unwrap(), 16);

    let text = schedule.function().unwrap().to_string();
    assert!(text.contains("v0 = T.axis.spatial(128, i_0 * 16 + ax0)"), "{text}");
    assert!(text.contains("v1 = T.axis.spatial(128, k_0 * 16 + ax1)"), "{text}");
    assert!(text.contains("A_shared[v0, v1] = A[v0, v1]"), "{text}");
    assert!(text.contains("v0 = T.axis.spatial(128, k_0 * 16 + ax0)"), "{text}");
    assert!(text.contains("v1 = T.axis.spatial(128, j_0 * 16 + ax1)"), "{text}");
    assert!(text.contains("B_shared[v0, v1] = B[v0, v1]"), "{text}");
}

#[test]
fn bind_sets_loop_kind() {
    let mut schedule = Schedule::new(gemm()).unwrap();
    let c = schedule.get_block("C").unwrap();
    let i = schedule.get_loops(&c).unwrap()[0].clone();

    schedule.bind(&i, ForBind::BlockIdxX).unwrap();
    assert_eq!(schedule.get_loop_kind(&i).unwrap(), ForKind::Bind(ForBind::BlockIdxX));

    let text = schedule.function().unwrap().to_string();
    assert!(text.contains("target=\"blockIdx.x\""), "{text}");
}

#[test]
fn tree_arena_roundtrip() {
    let func = gemm();
    let schedule = Schedule::new(func.clone()).unwrap();
    assert_eq!(schedule.function().unwrap(), func);
}

#[test]
fn split_nondivisible_uses_predicate() {
    let mut schedule = Schedule::new(gemm()).unwrap();
    let c = schedule.get_block("C").unwrap();
    let i = schedule.get_loops(&c).unwrap()[0].clone();

    let (io, ii) = schedule.split(&i, 48).unwrap();
    assert_eq!(schedule.get_loop_extent(&io).unwrap(), 3);
    assert_eq!(schedule.get_loop_extent(&ii).unwrap(), 48);

    let text = schedule.function().unwrap().to_string();
    assert!(text.contains("for i_0 in T.serial(3):"), "{text}");
    assert!(text.contains("for i_1 in T.serial(48):"), "{text}");
    assert!(text.contains("# predicate: i_0 * 48 + i_1 < 128"), "{text}");
    assert!(text.contains("vi = T.axis.spatial(128, i_0 * 48 + i_1)"), "{text}");
}

#[test]
fn combined_split_reorder_parallel_vectorize() {
    let mut schedule = Schedule::new(gemm()).unwrap();
    let c = schedule.get_block("C").unwrap();
    let loops = schedule.get_loops(&c).unwrap();
    let (i, j, k) = (loops[0].clone(), loops[1].clone(), loops[2].clone());

    let (io, ii) = schedule.split(&i, 32).unwrap();
    let (jo, ji) = schedule.split(&j, 32).unwrap();
    schedule.reorder(&c, &[io.clone(), jo.clone(), k.clone(), ii.clone(), ji.clone()]).unwrap();
    schedule.parallel(&io).unwrap();
    schedule.vectorize(&ji).unwrap();

    assert!(schedule.get_loop_kind(&i).is_err());
    assert!(schedule.get_loop_kind(&j).is_err());

    let names: Vec<_> = schedule.get_loops(&c).unwrap().iter().map(|lop| lop.name().to_string()).collect();
    assert_eq!(names, vec!["i_0", "j_0", "k", "i_1", "j_1"]);

    let text = schedule.function().unwrap().to_string();
    assert!(text.contains("for i_0 in T.parallel(4):"), "{text}");
    assert!(text.contains("for j_0 in T.serial(4):"), "{text}");
    assert!(text.contains("for k in T.serial(128):"), "{text}");
    assert!(text.contains("for i_1 in T.serial(32):"), "{text}");
    assert!(text.contains("for j_1 in T.vectorized(32):"), "{text}");
    assert!(text.contains("vi = T.axis.spatial(128, i_0 * 32 + i_1)"), "{text}");
    assert!(text.contains("vj = T.axis.spatial(128, j_0 * 32 + j_1)"), "{text}");
}

#[test]
fn compute_at_after_split_is_noop() {
    let mut schedule = Schedule::new(gemm()).unwrap();
    let c = schedule.get_block("C").unwrap();
    let loops = schedule.get_loops(&c).unwrap();
    let (i, j, k) = (loops[0].clone(), loops[1].clone(), loops[2].clone());

    let (io, ii) = schedule.split(&i, 32).unwrap();
    schedule.compute_at(&c, &io).unwrap();

    assert!(schedule.get_loop_kind(&io).is_ok());
    assert!(schedule.get_loop_kind(&ii).is_ok());
    assert!(schedule.get_loop_kind(&j).is_ok());
    assert!(schedule.get_loop_kind(&k).is_ok());

    let names: Vec<_> = schedule.get_loops(&c).unwrap().iter().map(|lop| lop.name().to_string()).collect();
    assert_eq!(names, vec!["i_0", "i_1", "j", "k"]);

    let text = schedule.function().unwrap().to_string();
    assert!(text.contains("vi = T.axis.spatial(128, i_0 * 32 + i_1)"), "{text}");
}

#[test]
fn verify_rejects_stale_parent() {
    let mut schedule = Schedule::new(gemm()).unwrap();
    let c = schedule.get_block("C").unwrap();
    schedule.graph.set_parent(c.id(), None).unwrap();
    assert!(schedule.verify().is_err());
}
