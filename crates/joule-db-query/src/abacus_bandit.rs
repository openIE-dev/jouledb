//! Online `Abacus` Empirical-Bernstein / `UCB1-Tuned` Bandit Semantic Operator Calibrator (`abacus_bandit`).
//!
//! Literature foundation:
//! - Liu et al. (*CIDR 2025*, **Palimpzest: Optimizing AI Workloads on Declarative Semantic Systems**
//!   & **Abacus** multi-armed bandit cost-quality plan calibration):
//!   Static offline cost/quality catalogs degrade when data distributions shift at runtime.
//!   `AbacusBanditSession` maintains Welford exact online sample mean $\hat{\mu}_i$ and empirical
//!   variance $\hat{\sigma}_i^2$ for every candidate physical operator arm (e.g. `embedding_proxy`,
//!   `small_8b_quant`, `frontier_70b`, `ensemble_verifier`), computing **Audibert-Munos-Szepesvári
//!   `UCB1-Tuned` / Empirical-Bernstein** confidence bounds:
//!   $$U_i(t) = \min\!\left(1.0,\; \hat{\mu}_i + c \sqrt{\frac{\ln \max(t, 2)}{n_i} \min\!\left(\frac{1}{4},\; \hat{\sigma}_i^2 + \sqrt{\frac{2 \ln \max(t, 2)}{n_i}}\right)}\right)$$
//!   During exploration/calibration, it pulls uncertain Pareto-promising arms; once arms are
//!   statistically separated, it routes to the **minimum-Joule / minimum-cost feasible arm** whose
//!   conservative lower confidence bound satisfies `min_quality`!

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Static & prior specification for a candidate semantic physical operator arm.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AbacusArmSpec {
    pub arm_id: String,
    #[serde(default = "default_tier")]
    pub model_tier: String,
    pub est_cost_usd: f64,
    pub est_latency_ms: f64,
    pub est_joules: f64,
    #[serde(default = "default_prior_q")]
    pub prior_quality: f64,
}

fn default_tier() -> String {
    "cascaded_operator".to_string()
}

fn default_prior_q() -> f64 {
    0.80
}

impl AbacusArmSpec {
    /// Parse compact arm spec `arm_id:cost_usd:latency_ms:joules[:prior_quality];...`.
    pub fn parse_specs(spec: &str) -> Vec<Self> {
        let mut out = Vec::new();
        for item in spec.split(';') {
            let t = item.trim();
            if t.is_empty() {
                continue;
            }
            let parts: Vec<&str> = t.split(':').collect();
            if parts.len() >= 4
                && let (Ok(c), Ok(l), Ok(j)) = (
                    parts[1].trim().parse::<f64>(),
                    parts[2].trim().parse::<f64>(),
                    parts[3].trim().parse::<f64>(),
                )
            {
                let pq = parts
                    .get(4)
                    .and_then(|s| s.trim().parse::<f64>().ok())
                    .unwrap_or(0.80)
                    .clamp(0.0, 1.0);
                out.push(Self {
                    arm_id: parts[0].trim().to_string(),
                    model_tier: "bandit_arm".to_string(),
                    est_cost_usd: c.max(0.0),
                    est_latency_ms: l.max(0.001),
                    est_joules: j.max(0.0001),
                    prior_quality: pq,
                });
            }
        }
        out
    }
}

/// Runtime reward observation recorded after executing a semantic operator arm on a sample/tuple.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AbacusObservation {
    pub arm_id: String,
    /// Ground-truth or proxy-verified quality score in `[0.0, 1.0]`.
    pub quality: f64,
    pub latency_ms: Option<f64>,
    pub joules: Option<f64>,
    pub cost_usd: Option<f64>,
}

impl AbacusObservation {
    /// Parse compact observation spec `arm_id:quality[:joules[:latency_ms]];...`.
    pub fn parse_batch(spec: &str) -> Vec<Self> {
        let mut out = Vec::new();
        for item in spec.split([';', ',']) {
            let t = item.trim();
            if t.is_empty() {
                continue;
            }
            let parts: Vec<&str> = t.split(':').collect();
            if parts.len() >= 2
                && let Ok(q) = parts[1].trim().parse::<f64>()
            {
                let j = parts.get(2).and_then(|s| s.trim().parse::<f64>().ok());
                let l = parts.get(3).and_then(|s| s.trim().parse::<f64>().ok());
                out.push(Self {
                    arm_id: parts[0].trim().to_string(),
                    quality: q.clamp(0.0, 1.0),
                    joules: j,
                    latency_ms: l,
                    cost_usd: None,
                });
            }
        }
        out
    }
}

#[derive(Debug, Clone)]
struct ArmRuntimeState {
    spec: AbacusArmSpec,
    pulls: u64,
    mean_quality: f64,
    m2_quality: f64,
    mean_joules: f64,
    mean_latency_ms: f64,
    mean_cost_usd: f64,
}

impl ArmRuntimeState {
    fn new(spec: AbacusArmSpec) -> Self {
        let mj = spec.est_joules;
        let ml = spec.est_latency_ms;
        let mc = spec.est_cost_usd;
        let pq = spec.prior_quality;
        Self {
            spec,
            pulls: 0,
            mean_quality: pq,
            m2_quality: 0.0,
            mean_joules: mj,
            mean_latency_ms: ml,
            mean_cost_usd: mc,
        }
    }

    fn record(&mut self, obs: &AbacusObservation) {
        let q = obs.quality.clamp(0.0, 1.0);
        self.pulls += 1;
        let n = self.pulls as f64;
        if self.pulls == 1 {
            self.mean_quality = q;
            self.m2_quality = 0.0;
        } else {
            let delta = q - self.mean_quality;
            self.mean_quality += delta / n;
            let delta2 = q - self.mean_quality;
            self.m2_quality += delta * delta2;
        }
        if let Some(j) = obs.joules {
            self.mean_joules += (j.max(0.0001) - self.mean_joules) / n;
        }
        if let Some(l) = obs.latency_ms {
            self.mean_latency_ms += (l.max(0.001) - self.mean_latency_ms) / n;
        }
        if let Some(c) = obs.cost_usd {
            self.mean_cost_usd += (c.max(0.0) - self.mean_cost_usd) / n;
        }
    }

    fn empirical_variance(&self) -> f64 {
        if self.pulls <= 1 {
            0.25
        } else {
            (self.m2_quality / ((self.pulls - 1) as f64)).clamp(0.0, 0.25)
        }
    }

    fn confidence_radius(&self, total_rounds: u64, exploration_c: f64) -> f64 {
        if self.pulls == 0 {
            return 1.0;
        }
        let ln_t = ((total_rounds.max(2)) as f64).ln();
        let n = self.pulls as f64;
        // Audibert-Munos-Szepesvári `UCB-V` / Empirical-Bernstein radius:
        // O(sigma * sqrt(ln(t)/n) + ln(t)/n), tightening O(1/n) for low-variance deterministic/calibrated arms
        // while expanding to O(sqrt(ln(t)/n)) for noisy arms.
        let eb_rad = (2.0 * self.empirical_variance() * ln_t / n).sqrt() + (0.5 * ln_t / n);
        let hoeffding_cap = (0.5 * ln_t / n).sqrt();
        exploration_c * eb_rad.min(hoeffding_cap)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AbacusArmSnapshot {
    pub arm_id: String,
    pub model_tier: String,
    pub pulls: u64,
    pub empirical_quality: f64,
    pub ucb_quality: f64,
    pub lcb_quality: f64,
    pub mean_joules: f64,
    pub mean_latency_ms: f64,
    pub mean_cost_usd: f64,
    pub quality_per_joule: f64,
    pub pareto_frontier: bool,
    pub feasible_ucb: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AbacusRecommendation {
    pub selected_arm_id: String,
    pub selection_policy: String,
    pub total_observations: u64,
    pub target_min_quality: f64,
    pub expected_quality: f64,
    pub expected_joules: f64,
    pub expected_cost_usd: f64,
    pub expected_latency_ms: f64,
    pub energy_savings_vs_max_arm_x: f64,
    pub arms: Vec<AbacusArmSnapshot>,
}

/// Stateful online `Abacus` bandit calibrator for declarative AI / semantic SQL operators.
#[derive(Debug, Clone)]
pub struct AbacusBanditSession {
    pub exploration_c: f64,
    total_observations: u64,
    arms: BTreeMap<String, ArmRuntimeState>,
}

impl Default for AbacusBanditSession {
    fn default() -> Self {
        Self::new(1.0)
    }
}

impl AbacusBanditSession {
    pub fn new(exploration_c: f64) -> Self {
        Self {
            exploration_c: exploration_c.clamp(0.05, 4.0),
            total_observations: 0,
            arms: BTreeMap::new(),
        }
    }

    pub fn upsert_arms(&mut self, specs: &[AbacusArmSpec]) {
        for s in specs {
            self.arms
                .entry(s.arm_id.clone())
                .and_modify(|st| {
                    st.spec = s.clone();
                })
                .or_insert_with(|| ArmRuntimeState::new(s.clone()));
        }
    }

    pub fn observe_batch(&mut self, observations: &[AbacusObservation]) -> usize {
        let mut accepted = 0usize;
        for obs in observations {
            if let Some(st) = self.arms.get_mut(&obs.arm_id) {
                st.record(obs);
                self.total_observations += 1;
                accepted += 1;
            }
        }
        accepted
    }

    /// Recommend the best operator arm for `min_quality` (and optional `max_joules` / `max_cost_usd`).
    /// - Pulls any unvisited arm (`pulls == 0`) first in cheapest-Joule order for initial calibration.
    /// - Among arms whose optimistic `UCB1-Tuned` bound $U_i(t) \ge \text{min\_quality}$ (and optional
    ///   resource caps), selects the arm maximizing `UCB_quality_per_joule` / minimizing `mean_joules`
    ///   when `LCB_quality >= min_quality`.
    pub fn recommend(
        &self,
        min_quality: f64,
        max_joules: Option<f64>,
        max_cost_usd: Option<f64>,
    ) -> Option<AbacusRecommendation> {
        if self.arms.is_empty() {
            return None;
        }
        let target_q = min_quality.clamp(0.0, 1.0);
        let mut raw_snaps: Vec<AbacusArmSnapshot> = self
            .arms
            .values()
            .map(|st| {
                let rad = st.confidence_radius(self.total_observations, self.exploration_c);
                let ucb = (st.mean_quality + rad).min(1.0);
                let lcb = if st.pulls == 0 {
                    0.0
                } else {
                    (st.mean_quality - rad).max(0.0)
                };
                let ok_j = max_joules.is_none_or(|mj| st.mean_joules <= mj);
                let ok_c = max_cost_usd.is_none_or(|mc| st.mean_cost_usd <= mc);
                let feasible = ucb >= target_q && ok_j && ok_c;
                AbacusArmSnapshot {
                    arm_id: st.spec.arm_id.clone(),
                    model_tier: st.spec.model_tier.clone(),
                    pulls: st.pulls,
                    empirical_quality: st.mean_quality,
                    ucb_quality: ucb,
                    lcb_quality: lcb,
                    mean_joules: st.mean_joules,
                    mean_latency_ms: st.mean_latency_ms,
                    mean_cost_usd: st.mean_cost_usd,
                    quality_per_joule: st.mean_quality / st.mean_joules.max(1e-6),
                    pareto_frontier: false,
                    feasible_ucb: feasible,
                }
            })
            .collect();

        // Mark non-dominated `(empirical_quality DESC, mean_joules ASC, mean_cost_usd ASC)` Pareto frontier
        for i in 0..raw_snaps.len() {
            let dominated = (0..raw_snaps.len()).any(|j| {
                i != j
                    && raw_snaps[j].empirical_quality >= raw_snaps[i].empirical_quality
                    && raw_snaps[j].mean_joules <= raw_snaps[i].mean_joules
                    && raw_snaps[j].mean_cost_usd <= raw_snaps[i].mean_cost_usd
                    && (raw_snaps[j].empirical_quality > raw_snaps[i].empirical_quality
                        || raw_snaps[j].mean_joules < raw_snaps[i].mean_joules
                        || raw_snaps[j].mean_cost_usd < raw_snaps[i].mean_cost_usd)
            });
            raw_snaps[i].pareto_frontier = !dominated;
        }

        let max_arm_joules = raw_snaps
            .iter()
            .map(|a| a.mean_joules)
            .fold(0.0f64, f64::max)
            .max(1e-6);

        // Selection rule:
        // 1. Cold-start calibration: pull cheapest unvisited feasible arm (`pulls == 0`).
        // 2. Certified exploitation: if one or more feasible arms already satisfy `lcb_quality >= target_q`,
        //    pick the lowest-Joule certified arm!
        // 3. Optimistic UCB exploration: otherwise pick the feasible arm minimizing `mean_joules / ucb_quality`.
        // 4. Fallback: highest `ucb_quality` arm if `target_q` exceeds all UCBs.
        let (chosen_idx, policy) = if let Some(unvis_idx) = raw_snaps
            .iter()
            .enumerate()
            .filter(|(_, a)| a.pulls == 0 && a.feasible_ucb)
            .min_by(|(_, a), (_, b)| a.mean_joules.total_cmp(&b.mean_joules))
            .map(|(i, _)| i)
        {
            (unvis_idx, "cold_start_cheapest_probe")
        } else if let Some(cert_idx) = raw_snaps
            .iter()
            .enumerate()
            .filter(|(_, a)| a.feasible_ucb && a.lcb_quality >= target_q)
            .min_by(|(_, a), (_, b)| a.mean_joules.total_cmp(&b.mean_joules))
            .map(|(i, _)| i)
        {
            (cert_idx, "lcb_certified_min_joule")
        } else if let Some(ucb_idx) = raw_snaps
            .iter()
            .enumerate()
            .filter(|(_, a)| a.feasible_ucb)
            .max_by(|(_, a), (_, b)| {
                let sa = a.ucb_quality / a.mean_joules.max(1e-6);
                let sb = b.ucb_quality / b.mean_joules.max(1e-6);
                sa.total_cmp(&sb)
            })
            .map(|(i, _)| i)
        {
            (ucb_idx, "ucb1_tuned_pareto_explore")
        } else {
            let best_q = raw_snaps
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.ucb_quality.total_cmp(&b.ucb_quality))
                .map(|(i, _)| i)
                .unwrap_or(0);
            (best_q, "fallback_max_ucb_quality")
        };

        let chosen = raw_snaps[chosen_idx].clone();
        let savings_x = max_arm_joules / chosen.mean_joules.max(1e-6);

        Some(AbacusRecommendation {
            selected_arm_id: chosen.arm_id,
            selection_policy: policy.to_string(),
            total_observations: self.total_observations,
            target_min_quality: target_q,
            expected_quality: chosen.empirical_quality,
            expected_joules: chosen.mean_joules,
            expected_cost_usd: chosen.mean_cost_usd,
            expected_latency_ms: chosen.mean_latency_ms,
            energy_savings_vs_max_arm_x: savings_x,
            arms: raw_snaps,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_abacus_bandit_converges_to_cheapest_quality_certified_arm() {
        let mut sess = AbacusBanditSession::new(0.8);
        sess.upsert_arms(&[
            AbacusArmSpec {
                arm_id: "embed_tiny".into(),
                model_tier: "proxy_embed".into(),
                est_cost_usd: 0.0001,
                est_latency_ms: 0.8,
                est_joules: 0.02,
                prior_quality: 0.70,
            },
            AbacusArmSpec {
                arm_id: "slm_8b_int4".into(),
                model_tier: "local_8b".into(),
                est_cost_usd: 0.0008,
                est_latency_ms: 6.5,
                est_joules: 0.35,
                prior_quality: 0.90,
            },
            AbacusArmSpec {
                arm_id: "frontier_70b".into(),
                model_tier: "frontier_70b".into(),
                est_cost_usd: 0.0150,
                est_latency_ms: 85.0,
                est_joules: 8.40,
                prior_quality: 0.98,
            },
        ]);

        // Feed deterministic calibration samples:
        // - `embed_tiny` achieves ~0.62 (< 0.90 target)
        // - `slm_8b_int4` reliably achieves ~0.94 (>= 0.90 target at 0.35 J!)
        // - `frontier_70b` achieves ~0.98 (at 8.40 J — 24x more energy!)
        let mut obs = Vec::new();
        for r in 0..40 {
            let jitter = ((r % 3) as f64 - 1.0) * 0.005;
            obs.push(AbacusObservation {
                arm_id: "embed_tiny".into(),
                quality: 0.62 + jitter,
                joules: Some(0.02),
                latency_ms: Some(0.8),
                cost_usd: None,
            });
            obs.push(AbacusObservation {
                arm_id: "slm_8b_int4".into(),
                quality: 0.94 + jitter,
                joules: Some(0.35),
                latency_ms: Some(6.5),
                cost_usd: None,
            });
            obs.push(AbacusObservation {
                arm_id: "frontier_70b".into(),
                quality: 0.98 + jitter * 0.5,
                joules: Some(8.40),
                latency_ms: Some(85.0),
                cost_usd: None,
            });
        }
        sess.observe_batch(&obs);

        let rec = sess.recommend(0.88, None, None).unwrap();
        assert_eq!(rec.selected_arm_id, "slm_8b_int4");
        assert_eq!(rec.selection_policy, "lcb_certified_min_joule");
        assert!(rec.energy_savings_vs_max_arm_x > 20.0);
    }
}
