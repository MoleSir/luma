use super::*;
use crate::tir::{BlockBuilder, DataType, PrimFuncBuilder, grid};

fn gemm() -> PrimFunc {
    let mut func_builder = PrimFuncBuilder::new("main");
    let a = func_builder.param("A", [128, 128], DataType::Float32);
    let b = func_builder.param("B", [128, 128], DataType::Float32);
    let c = func_builder.param("C", [128, 128], DataType::Float32);

    let body = grid([("i", 128), ("j", 128), ("k", 128)], |[i, j, k]| {
        let mut builder = BlockBuilder::new();
        let vi = builder.spatial_axis("vi", 128, i);
        let vj = builder.spatial_axis("vj", 128, j);
        let vk = builder.reduce_axis("vk", 128, k);
        builder
            .init(c.store([&vi, &vj], 0.0f32))
            .body(c.store([&vi, &vj], a.load([&vi, &vk]) * b.load([&vk, &vj])));
        builder.build("C").unwrap()
    });

    func_builder.finish(body)
}

#[test]
fn arena_plumbing_works() {
    let mut schedule = Schedule::new(gemm()).unwrap();

    let c = schedule.get_block("C").unwrap();
    let loops = schedule.get_loops(&c).unwrap();
    assert_eq!(loops.len(), 3);
    let i = loops[0].clone();
    assert_eq!(schedule.get_loop_extent(i.clone()).unwrap(), 128);
    assert_eq!(schedule.get_loop_kind(i.clone()).unwrap(), ForKind::Serial);

    schedule.parallel(i.clone()).unwrap();
    assert_eq!(schedule.get_loop_kind(i).unwrap(), ForKind::Parallel);

    // Round-trip through the tree representation keeps working.
    let func = schedule.prim_func().expect("");
    assert!(func.to_string().contains("with T.block(\"C\")"));
}

#[test]
fn split_gemm_i() {
    let mut schedule = Schedule::new(gemm()).unwrap();
    let c = schedule.get_block("C").unwrap();
    let i = schedule.get_loops(&c).unwrap()[0].clone();

    let (io, ii) = schedule.split(i.clone(), 32).unwrap();
    assert_eq!(schedule.get_loop_extent(io).unwrap(), 4);
    assert_eq!(schedule.get_loop_extent(ii).unwrap(), 32);
    assert!(schedule.get_loop_kind(i).is_err());

    let loops = schedule.get_loops(&c).unwrap();
    assert_eq!(loops.len(), 4);
    assert_eq!(loops[0].name(), "i_0");
    assert_eq!(loops[1].name(), "i_1");

    let text = schedule.prim_func().unwrap().to_string();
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

    let text = schedule.prim_func().unwrap().to_string();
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
    assert_eq!(schedule.get_loop_extent(ij.clone()).unwrap(), 16384);
    assert_eq!(schedule.get_loop_kind(ij).unwrap(), ForKind::Serial);
    assert!(schedule.get_loop_kind(i).is_err());
    assert!(schedule.get_loop_kind(j).is_err());

    let names: Vec<_> = schedule.get_loops(&c).unwrap().iter().map(|lop| lop.name().to_string()).collect();
    assert_eq!(names, vec!["i_fused", "k"]);

    let text = schedule.prim_func().unwrap().to_string();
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
fn compute_at_gemm_j() {
    let mut schedule = Schedule::new(gemm()).unwrap();
    let c = schedule.get_block("C").unwrap();
    let loops = schedule.get_loops(&c).unwrap();
    let (i, j, k) = (loops[0].clone(), loops[1].clone(), loops[2].clone());
    let old_k_id = k.id();

    schedule.compute_at(c.clone(), j.clone()).unwrap();

    // 旧 k 被重建，i/j 仍然有效
    assert!(schedule.get_loop_kind(k).is_err());
    assert!(schedule.get_loop_kind(i).is_ok());
    assert!(schedule.get_loop_kind(j.clone()).is_ok());

    // j 的 body 现在是新的 k 循环
    assert_ne!(schedule.as_for(j.id()).unwrap().body, old_k_id);

    let names: Vec<_> = schedule.get_loops(&c).unwrap().iter().map(|lop| lop.name().to_string()).collect();
    assert_eq!(names, vec!["i", "j", "k"]);

    let text = schedule.prim_func().unwrap().to_string();
    assert!(text.contains("for k in T.serial(128):"), "{text}");
    assert!(text.contains("vk = T.axis.reduce(128, k)"), "{text}");
}

#[test]
fn tree_arena_roundtrip() {
    let func = gemm();
    let schedule = Schedule::new(func.clone()).unwrap();
    assert_eq!(schedule.prim_func().unwrap(), func);
}

#[test]
fn split_nondivisible_uses_predicate() {
    let mut schedule = Schedule::new(gemm()).unwrap();
    let c = schedule.get_block("C").unwrap();
    let i = schedule.get_loops(&c).unwrap()[0].clone();

    let (io, ii) = schedule.split(i, 48).unwrap();
    assert_eq!(schedule.get_loop_extent(io).unwrap(), 3);
    assert_eq!(schedule.get_loop_extent(ii).unwrap(), 48);

    let text = schedule.prim_func().unwrap().to_string();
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

    let (io, ii) = schedule.split(i.clone(), 32).unwrap();
    let (jo, ji) = schedule.split(j.clone(), 32).unwrap();
    schedule.reorder(&c, &[io.clone(), jo.clone(), k.clone(), ii.clone(), ji.clone()]).unwrap();
    schedule.parallel(io.clone()).unwrap();
    schedule.vectorize(ji.clone()).unwrap();

    assert!(schedule.get_loop_kind(i).is_err());
    assert!(schedule.get_loop_kind(j).is_err());

    let names: Vec<_> = schedule.get_loops(&c).unwrap().iter().map(|lop| lop.name().to_string()).collect();
    assert_eq!(names, vec!["i_0", "j_0", "k", "i_1", "j_1"]);

    let text = schedule.prim_func().unwrap().to_string();
    assert!(text.contains("for i_0 in T.parallel(4):"), "{text}");
    assert!(text.contains("for j_0 in T.serial(4):"), "{text}");
    assert!(text.contains("for k in T.serial(128):"), "{text}");
    assert!(text.contains("for i_1 in T.serial(32):"), "{text}");
    assert!(text.contains("for j_1 in T.vectorized(32):"), "{text}");
    assert!(text.contains("vi = T.axis.spatial(128, i_0 * 32 + i_1)"), "{text}");
    assert!(text.contains("vj = T.axis.spatial(128, j_0 * 32 + j_1)"), "{text}");
}

#[test]
fn compute_at_after_split() {
    let mut schedule = Schedule::new(gemm()).unwrap();
    let c = schedule.get_block("C").unwrap();
    let loops = schedule.get_loops(&c).unwrap();
    let (i, j, k) = (loops[0].clone(), loops[1].clone(), loops[2].clone());

    let (io, ii) = schedule.split(i, 32).unwrap();
    schedule.compute_at(c.clone(), io.clone()).unwrap();

    assert!(schedule.get_loop_kind(io).is_ok());
    assert!(schedule.get_loop_kind(ii).is_err());
    assert!(schedule.get_loop_kind(j).is_err());
    assert!(schedule.get_loop_kind(k).is_err());

    let names: Vec<_> = schedule.get_loops(&c).unwrap().iter().map(|lop| lop.name().to_string()).collect();
    assert_eq!(names, vec!["i_0", "i_1", "j", "k"]);

    let text = schedule.prim_func().unwrap().to_string();
    assert!(text.contains("vi = T.axis.spatial(128, i_0 * 32 + i_1)"), "{text}");
}

#[test]
fn verify_rejects_stale_parent() {
    let mut schedule = Schedule::new(gemm()).unwrap();
    let c = schedule.get_block("C").unwrap();
    schedule.arena.set_parent(c.id(), None).unwrap();
    assert!(schedule.verify().is_err());
}
