//! Task filtering and LoRA super-adapter merging for harness adapters.
//!
//! The two ideas worth stealing from Hugging Face's harness-adapters-at-scale
//! recipe (https://huggingface.co/blog/harness-adapters-at-scale):
//!
//! 1. **Task filter** — train only on tasks the base model *sometimes*
//!    solves. Always-solved / never-solved tasks give GRPO no learning
//!    signal. Validate each task's verifier first (the `openenv validate`
//!    checks).
//! 2. **Super-adapter merge** — three LoRA adapters trained on different
//!    harnesses point in nearly orthogonal directions (cosine similarity
//!    ~0.01-0.02), so they merge cleanly: concatenate A along the rank
//!    dimension and B along the columns (PEFT `combination_type="cat"`),
//!    scale by weight `w = 0.5`. `B_cat @ A_cat == B1@A1 + B2@A2 + B3@A3`.
//!
//! Std only, no crates. Run the tests with `cargo test`.

// ---------------------------------------------------------------------------
// 1) Task filter — same rule as python/task_filter.py.
// ---------------------------------------------------------------------------

/// One task's attempts against the base model. `true` = solved.
pub struct TaskResult {
    pub id: String,
    pub attempts: Vec<bool>,
}

/// Split task results into (qualified, always_solved, never_solved).
/// Tasks with fewer than `min_attempts` attempts are skipped.
pub fn qualify(
    results: &[TaskResult],
    min_attempts: usize,
) -> (Vec<String>, Vec<String>, Vec<String>) {
    let (mut qualified, mut always, mut never) = (vec![], vec![], vec![]);
    for r in results {
        if r.attempts.len() < min_attempts {
            continue;
        }
        let solved = r.attempts.iter().filter(|&&x| x).count();
        match solved {
            0 => never.push(r.id.clone()),
            n if n == r.attempts.len() => always.push(r.id.clone()),
            _ => qualified.push(r.id.clone()),
        }
    }
    (qualified, always, never)
}

// ---------------------------------------------------------------------------
// 2) Verifier checks — the `openenv validate` semantic checks, simplified.
// ---------------------------------------------------------------------------

/// Returns (check name, passed) for the four checks.
/// `run_reference` re-runs the reference solution fresh and returns its reward.
pub fn validate_verifier<V: Fn(&str) -> f32, R: Fn() -> f32>(
    verifier: V,
    reference: &str,
    noop: &str,
    wrong: &str,
    run_reference: R,
    max_reward: f32,
) -> [(&'static str, bool); 4] {
    [
        // oracle_max: the reference solution must earn the maximum reward.
        ("oracle_max", verifier(reference) == max_reward),
        // floor_gap: doing nothing must score clearly lower than the reference.
        ("floor_gap", verifier(noop) < verifier(reference)),
        // canary_floor: a known-wrong solution must not score above doing nothing.
        ("canary_floor", verifier(wrong) <= verifier(noop)),
        // determinism: replaying the reference must give the same reward.
        ("determinism", run_reference() == run_reference()),
    ]
}

// ---------------------------------------------------------------------------
// 3) Super-adapter merge — row-major f32, no crates.
// ---------------------------------------------------------------------------

/// A LoRA adapter: `a` is (r, in), `b` is (out, r), both row-major.
pub struct Lora {
    pub a: Vec<f32>,
    pub b: Vec<f32>,
    pub r: usize,
    pub in_dim: usize,
    pub out_dim: usize,
}

/// Merge adapters by concatenating A along rows and B along columns,
/// scaling B by `weight`. The merged adapter has rank `3 * r`.
/// `B_cat @ A_cat == B1@A1 + B2@A2 + B3@A3`, so the merged update is
/// `weight * (dW1 + dW2 + dW3)`.
pub fn merge_adapters(adapters: &[Lora], weight: f32) -> Lora {
    let (r, in_dim, out_dim) = (adapters[0].r, adapters[0].in_dim, adapters[0].out_dim);
    let mut a_cat = Vec::with_capacity(3 * r * in_dim);
    for l in adapters {
        a_cat.extend_from_slice(&l.a);
    } // (3r, in)
    let mut b_cat = vec![0.0; out_dim * 3 * r]; // (out, 3r)
    for (k, l) in adapters.iter().enumerate() {
        for row in 0..out_dim {
            for col in 0..r {
                b_cat[row * 3 * r + k * r + col] = l.b[row * r + col] * weight;
            }
        }
    }
    Lora {
        a: a_cat,
        b: b_cat,
        r: 3 * r,
        in_dim,
        out_dim,
    }
}

/// Small check: delta-W times x, to verify a merge does what it should.
pub fn apply_delta(l: &Lora, x: &[f32]) -> Vec<f32> {
    let mut ax = vec![0.0; l.r];
    for i in 0..l.r {
        ax[i] = (0..l.in_dim).map(|j| l.a[i * l.in_dim + j] * x[j]).sum();
    }
    (0..l.out_dim)
        .map(|i| (0..l.r).map(|j| l.b[i * l.r + j] * ax[j]).sum())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qualify_splits() {
        let results = vec![
            TaskResult {
                id: "t-sometimes".into(),
                attempts: vec![true, false, true, false],
            },
            TaskResult {
                id: "t-always".into(),
                attempts: vec![true, true, true, true],
            },
            TaskResult {
                id: "t-never".into(),
                attempts: vec![false, false, false, false],
            },
            TaskResult {
                id: "t-too-few".into(),
                attempts: vec![true, false],
            },
        ];
        let (qualified, always, never) = qualify(&results, 4);
        assert_eq!(qualified, vec!["t-sometimes"]);
        assert_eq!(always, vec!["t-always"]);
        assert_eq!(never, vec!["t-never"]);
    }

    #[test]
    fn merge_is_weighted_sum_of_updates() {
        // r = 1, in = 1, out = 1. Deltas: 1*1=1, 2*1=2, 1*2=2.
        // Merged delta must be 0.5 * (1 + 2 + 2) = 2.5.
        let adapters = vec![
            Lora { a: vec![1.0], b: vec![1.0], r: 1, in_dim: 1, out_dim: 1 },
            Lora { a: vec![2.0], b: vec![1.0], r: 1, in_dim: 1, out_dim: 1 },
            Lora { a: vec![1.0], b: vec![2.0], r: 1, in_dim: 1, out_dim: 1 },
        ];
        let merged = merge_adapters(&adapters, 0.5);
        assert_eq!(merged.r, 3);
        assert_eq!(apply_delta(&merged, &[1.0]), vec![2.5]);
        assert_eq!(apply_delta(&merged, &[2.0]), vec![5.0]);
    }
}
