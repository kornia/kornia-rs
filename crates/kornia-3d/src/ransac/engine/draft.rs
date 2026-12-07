//! Draft-only experiment switches for the guided-sampling evaluation.
//!
//! `KORNIA_RANSAC_DRAFT` holds comma-separated flags, read once per process:
//! `lo_start=<n>` (the first draw at which local optimization may run),
//! `fixed_draws` (the adaptive cap never stops a run early) and `exhaustive`
//! (raw candidates are scored without a pruning bound). Unknown flags are
//! ignored. This module is removed before the change is proposed upstream.

use std::sync::OnceLock;

/// The parsed `KORNIA_RANSAC_DRAFT` flags.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DraftFlags {
    /// Override of the local-optimization start draw.
    pub lo_start: Option<usize>,
    /// Make every adaptive cap run its whole budget.
    pub fixed_draws: bool,
    /// Score raw candidates without a pruning bound.
    pub exhaustive: bool,
}

/// The process's draft flags.
pub(crate) fn draft_flags() -> &'static DraftFlags {
    static FLAGS: OnceLock<DraftFlags> = OnceLock::new();
    FLAGS.get_or_init(|| {
        std::env::var("KORNIA_RANSAC_DRAFT")
            .map(|flags| parse_draft(&flags))
            .unwrap_or_default()
    })
}

/// Parse comma-separated flags, ignoring unknown ones.
fn parse_draft(flags: &str) -> DraftFlags {
    let mut parsed = DraftFlags::default();
    for flag in flags.split(',').map(str::trim) {
        match flag.split_once('=') {
            Some(("lo_start", value)) => parsed.lo_start = value.trim().parse().ok(),
            None if flag == "fixed_draws" => parsed.fixed_draws = true,
            None if flag == "exhaustive" => parsed.exhaustive = true,
            _ => {}
        }
    }
    parsed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_draft_reads_known_flags() {
        assert_eq!(
            parse_draft("lo_start=25,fixed_draws,exhaustive,junk"),
            DraftFlags {
                lo_start: Some(25),
                fixed_draws: true,
                exhaustive: true,
            }
        );
        assert_eq!(parse_draft(""), DraftFlags::default());
    }
}
