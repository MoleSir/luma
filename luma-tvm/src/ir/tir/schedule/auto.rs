use super::{BlockRef, LoopRef, Schedule};
use crate::ir::tir::{ForKind, Function, IterType, IterVar, Result};

/// Heuristic auto-scheduling parameters.
#[derive(Clone, Debug)]
pub struct AutoScheduleConfig {
    /// Target SIMD width in elements. Loops with a compatible extent are split
    /// and the inner part is marked `vectorized`.
    pub vector_width: usize,
    /// Upper bound for the outer tile of spatial loops in reduction blocks.
    pub tile_size: usize,
    /// Do not parallelize loops whose total iteration count is below this.
    pub min_parallel_work: usize,
}

impl Default for AutoScheduleConfig {
    fn default() -> Self {
        Self { vector_width: 4, tile_size: 32, min_parallel_work: 1024 }
    }
}

/// Auto-schedule a TIR function and return the transformed function.
///
/// The heuristics assume TE-style loop nests: spatial iterations write
/// disjoint buffer elements, so tiling/reordering/parallelization preserves
/// the program's meaning. Hand-written TIR with cross-iteration dependencies
/// should use [`Schedule`] directly.
pub fn auto_schedule(func: Function, config: &AutoScheduleConfig) -> Result<Function> {
    let mut schedule = Schedule::new(func)?;
    schedule.auto_schedule(config)?;
    schedule.function()
}

impl Schedule {
    /// Apply heuristic schedules to every untouched block in this function.
    pub fn auto_schedule(&mut self, config: &AutoScheduleConfig) -> Result<()> {
        let blocks = self.blocks();

        'blocks: for block in blocks {
            // 尝试对每个 block 进行优化，得到每个 block 的迭代
            let axes = self.as_block(block.id())?.iter_vars.clone();
            let loops = self.get_loops(&block)?;
            if axes.is_empty() || loops.len() != axes.len() {
                continue;
            }

            // 只能支持正常的顺序循环自动跳优化
            for lop in &loops {
                if self.get_loop_kind(lop.clone())? != ForKind::Serial {
                    continue 'blocks;
                }
            }
            
            // 判断 block 用到的 var 是否有 reduce，用不同的优化方法
            let reduce_count = axes.iter().filter(|axis| axis.iter_type == IterType::Reduce).count();
            if reduce_count == 0 {
                self.auto_schedule_elementwise(&loops, config)?;
            } else {
                self.auto_schedule_reduction(&block, &axes, &loops, config)?;
            }
        }

        Ok(())
    }

    fn auto_schedule_elementwise(&mut self, loops: &[LoopRef], config: &AutoScheduleConfig) -> Result<()> {
        let total = self.loop_work(loops)?;

        // 只有一层循环
        if loops.len() == 1 {
            let loop_ref = loops[0].clone();
            let extent = self.get_loop_extent(loop_ref.clone())?;

            // extent 是循环长度，找到小于 vector_width 但可以整除 extent 的作为 factor
            if let Some(factor) = divisor_at_most(extent, config.vector_width) {
                // extent 拆分为 factor 个内循环
                let (outer, inner) = self.split(loop_ref, factor)?;
                // 对所有 extent 并行，对 inner 进行向量化
                if total >= config.min_parallel_work && self.get_loop_extent(outer.clone())? > 1 {
                    self.parallel(outer)?;
                }
                self.vectorize(inner)?;
            // 找不到合适的 split，保证数量允许的情况下，并行化
            } else if total >= config.min_parallel_work && extent > 1 {
                self.parallel(loop_ref)?;
            }
            return Ok(());
        }

        // 有多层循环
        let outer = loops[0].clone();
        // 对最外层次的循环尝试并行化
        if total >= config.min_parallel_work && self.get_loop_extent(outer.clone())? > 1 {
            self.parallel(outer)?;
        }

        // 对最内层的循环，尝试 split 并向量化 inner
        let inner = loops.last().expect("non-empty loop list").clone();
        let extent = self.get_loop_extent(inner.clone())?;
        if let Some(factor) = divisor_at_most(extent, config.vector_width) {
            let (_, vector) = self.split(inner, factor)?;
            self.vectorize(vector)?;
        }

        Ok(())
    }

    fn auto_schedule_reduction(
        &mut self,
        block: &BlockRef,
        axes: &[IterVar],
        loops: &[LoopRef],
        config: &AutoScheduleConfig,
    ) -> Result<()> {
        // 收集：1. 总迭代数量、2. 一般的循环数量、3. reducetion 循环数量
        let total = self.loop_work(loops)?;
        let spatial_count = axes.iter().filter(|axis| axis.iter_type == IterType::Spatial).count();
        let reduce_count = axes.len() - spatial_count;

        // GEMM-like block: two spatial axes followed by one reduce axis.
        // GEMM：两个 spatial 循环 && 1 个 reduce 循环 && 前两个是 sptial、最后一个是 reduce。
        let gemm_like = spatial_count == 2
            && reduce_count == 1
            && axes[..2].iter().all(|axis| axis.iter_type == IterType::Spatial)
            && axes[2].iter_type == IterType::Reduce
            && loops.len() == 3;

        if gemm_like {
            // 针对 gemm 的优化
            let i = loops[0].clone();
            let j = loops[1].clone();
            let k = loops[2].clone();
            let m = self.get_loop_extent(i.clone())?;
            let n = self.get_loop_extent(j.clone())?;

            // 对外层 i, j 循环尝试 split
            if let (Some(tile_i), Some(tile_j)) = (proper_divisor_at_most(m, config.tile_size), proper_divisor_at_most(n, config.tile_size)) {
                // 对 i, j 进行 tile。重新排序顺序，把 i, j 外层放最外（很类似 CUDA 中的 tile，内部计算一个 tile 内部的结果，外层两个循环分配给 blockIdx.y/x）
                let (io, ii) = self.split(i, tile_i)?;
                let (jo, ji) = self.split(j, tile_j)?;
                self.reorder(block, &[io.clone(), jo.clone(), k, ii.clone(), ji.clone()])?;
                
                // 应该可以并行最外层
                if total >= config.min_parallel_work && self.get_loop_extent(io.clone())? > 1 {
                    self.parallel(io)?;
                }
                // 对最内的 j 进行向量化
                self.vectorize(ji)?;
                return Ok(());
            }
        }

        // Generic reduction: parallelize the outermost spatial loop only.
        if spatial_count > 0 && axes.first().is_some_and(|axis| axis.iter_type == IterType::Spatial) {
            let outer = loops[0].clone();
            if total >= config.min_parallel_work && self.get_loop_extent(outer.clone())? > 1 {
                self.parallel(outer)?;
            }
        }

        Ok(())
    }

    // 计算所有 loop 变量迭代数相乘
    fn loop_work(&self, loops: &[LoopRef]) -> Result<usize> {
        let mut work = 1usize;
        for lop in loops {
            work = work.saturating_mul(self.get_loop_extent(lop.clone())?);
        }
        Ok(work)
    }
}

/// Largest divisor of `len` that is at most `limit` (and at least 2).
fn divisor_at_most(len: usize, limit: usize) -> Option<usize> {
    if len < 2 || limit < 2 {
        return None;
    }
    let mut factor = limit.min(len);
    while factor > 1 && !len.is_multiple_of(factor) {
        factor -= 1;
    }
    (factor > 1).then_some(factor)
}

/// Like [`divisor_at_most`], but never returns `len` itself, so splitting
/// creates a non-trivial outer loop.
fn proper_divisor_at_most(len: usize, limit: usize) -> Option<usize> {
    divisor_at_most(len, limit).filter(|factor| *factor < len)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::te;
    use crate::ir::tir::DataType;
    use crate::runtime::c::generate_c;

    fn add_func(size: usize) -> Function {
        let a = te::placeholder(vec![size], DataType::Float32, "A").unwrap();
        let b = te::placeholder(vec![size], DataType::Float32, "B").unwrap();
        let c = te::compute(vec![size], "C", |axes| a.at([&axes[0]]) + b.at([&axes[0]])).unwrap();
        te::lower(&c).unwrap()
    }

    fn matmul_func(size: usize) -> Function {
        let a = te::placeholder(vec![size, size], DataType::Float32, "A").unwrap();
        let b = te::placeholder(vec![size, size], DataType::Float32, "B").unwrap();
        let k = te::reduce_axis("k", size);
        let c = te::compute(vec![size, size], "C", |axes| te::sum(a.at([&axes[0], &k.var]) * b.at([&k.var, &axes[1]]), k.clone())).unwrap();
        te::lower(&c).unwrap()
    }

    fn reduce_func(rows: usize, cols: usize) -> Function {
        let a = te::placeholder(vec![rows, cols], DataType::Float32, "A").unwrap();
        let k = te::reduce_axis("k", cols);
        let c = te::compute(vec![rows], "C", |axes| te::sum(a.at([&axes[0], &k.var]), k.clone())).unwrap();
        te::lower(&c).unwrap()
    }

    fn loop_extents(schedule: &Schedule, block: &BlockRef) -> Vec<usize> {
        schedule.get_loops(block).unwrap().into_iter().map(|lop| schedule.get_loop_extent(lop).unwrap()).collect()
    }

    fn loop_kinds(schedule: &Schedule, block: &BlockRef) -> Vec<ForKind> {
        schedule.get_loops(block).unwrap().into_iter().map(|lop| schedule.get_loop_kind(lop).unwrap()).collect()
    }

    #[test]
    fn schedules_elementwise() {
        let mut schedule = Schedule::new(add_func(4096)).unwrap();
        schedule.auto_schedule(&AutoScheduleConfig::default()).unwrap();

        let block = schedule.get_block("C").unwrap();
        assert_eq!(loop_extents(&schedule, &block), vec![1024, 4]);
        assert_eq!(loop_kinds(&schedule, &block), vec![ForKind::Parallel, ForKind::Vectorized]);

        let generated = generate_c(&schedule.function().unwrap()).unwrap();
        assert!(generated.source.contains("#pragma omp parallel for"), "{}", generated.source);
        assert!(generated.source.contains("#pragma omp simd"), "{}", generated.source);
    }

    #[test]
    fn schedules_gemm_like_reduction() {
        let mut schedule = Schedule::new(matmul_func(128)).unwrap();
        schedule.auto_schedule(&AutoScheduleConfig::default()).unwrap();

        let block = schedule.get_block("C").unwrap();
        assert_eq!(loop_extents(&schedule, &block), vec![4, 4, 128, 32, 32]);
        assert_eq!(
            loop_kinds(&schedule, &block),
            vec![ForKind::Parallel, ForKind::Serial, ForKind::Serial, ForKind::Serial, ForKind::Vectorized]
        );
        assert!(schedule.function().is_ok());
    }

    #[test]
    fn schedules_generic_reduction() {
        let mut schedule = Schedule::new(reduce_func(128, 128)).unwrap();
        schedule.auto_schedule(&AutoScheduleConfig::default()).unwrap();

        let block = schedule.get_block("C").unwrap();
        assert_eq!(loop_extents(&schedule, &block), vec![128, 128]);
        assert_eq!(loop_kinds(&schedule, &block), vec![ForKind::Parallel, ForKind::Serial]);
    }

    #[test]
    fn leaves_small_or_manually_scheduled_blocks_alone() {
        let mut schedule = Schedule::new(add_func(4)).unwrap();
        schedule.auto_schedule(&AutoScheduleConfig::default()).unwrap();

        let block = schedule.get_block("C").unwrap();
        assert_eq!(loop_extents(&schedule, &block), vec![1, 4]);
        assert_eq!(loop_kinds(&schedule, &block), vec![ForKind::Serial, ForKind::Vectorized]);

        let manually_scheduled = schedule.function().unwrap();
        let mut again = Schedule::new(manually_scheduled.clone()).unwrap();
        again.auto_schedule(&AutoScheduleConfig::default()).unwrap();
        assert_eq!(again.function().unwrap(), manually_scheduled);
    }

    #[test]
    fn small_reduction_stays_serial() {
        let func = reduce_func(2, 4);
        let scheduled = auto_schedule(func.clone(), &AutoScheduleConfig::default()).unwrap();
        assert_eq!(scheduled, func);
    }
}
