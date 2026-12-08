//! Draft experiment knob: `KORNIA_RANSAC_DRAFT`.
//!
//! Comma-separated flags, read once per process; unknown flags are ignored:
//! `verifier=none|wald|wald-fast|cm08|asprt|asprt-timed`,
//! `sprt_term=standard|corrected`
//! and `fixed_draws`. Unset, every entry point behaves as on `main`.
//!
//! The presets also leave the statistics of their SPRT verifier in a
//! thread-local ([`take_last_sprt_stats`]).

use super::sprt_walk::SprtStats;
use std::cell::Cell;
use std::sync::OnceLock;

/// Which candidate verifier a run uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum VerifierKind {
    /// The preset's own verifier.
    None,
    /// Wald's SPRT ([`super::SprtVerifier`]).
    Wald,
    /// Wald's SPRT decision rule on the chunked walk.
    WaldFast,
    /// Chum-Matas 2008 SPRT.
    ChumMatas,
    /// VSAC adaptive SPRT with a constant `t_M`.
    Adaptive,
    /// VSAC adaptive SPRT with a measured `t_M`.
    AdaptiveTimed,
}

/// The parsed `KORNIA_RANSAC_DRAFT` flags.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DraftFlags {
    /// `verifier=...`.
    pub verifier: VerifierKind,
    /// `sprt_term=corrected`.
    pub corrected_termination: bool,
    /// `fixed_draws`: run the whole draw budget.
    pub fixed_draws: bool,
}

/// Parse a comma-separated flag list; unknown flags and values are ignored.
fn parse_draft(s: &str) -> DraftFlags {
    let mut flags = DraftFlags {
        verifier: VerifierKind::None,
        corrected_termination: false,
        fixed_draws: false,
    };
    for flag in s.split(',').map(str::trim) {
        match flag {
            "verifier=wald" => flags.verifier = VerifierKind::Wald,
            "verifier=wald-fast" => flags.verifier = VerifierKind::WaldFast,
            "verifier=cm08" => flags.verifier = VerifierKind::ChumMatas,
            "verifier=asprt" => flags.verifier = VerifierKind::Adaptive,
            "verifier=asprt-timed" => flags.verifier = VerifierKind::AdaptiveTimed,
            "sprt_term=corrected" => flags.corrected_termination = true,
            "sprt_term=standard" => flags.corrected_termination = false,
            "fixed_draws" => flags.fixed_draws = true,
            _ => {}
        }
    }
    flags
}

#[cfg(test)]
thread_local! {
    static OVERRIDE: std::cell::Cell<Option<DraftFlags>> = const { std::cell::Cell::new(None) };
}

/// The active flags: a test override on this thread, else `KORNIA_RANSAC_DRAFT`
/// parsed once per process.
pub(crate) fn draft_flags() -> DraftFlags {
    #[cfg(test)]
    if let Some(flags) = OVERRIDE.with(|o| o.get()) {
        return flags;
    }
    static FLAGS: OnceLock<DraftFlags> = OnceLock::new();
    *FLAGS.get_or_init(|| parse_draft(&std::env::var("KORNIA_RANSAC_DRAFT").unwrap_or_default()))
}

/// Override the flags on this thread (`None` restores the environment's).
#[cfg(test)]
pub(crate) fn set_draft_for_test(flags: Option<DraftFlags>) {
    OVERRIDE.with(|o| o.set(flags));
}

thread_local! {
    /// Statistics of the SPRT verifier of this thread's last preset run.
    static LAST_SPRT_STATS: Cell<Option<SprtStats>> = const { Cell::new(None) };
}

/// Record the statistics of this thread's preset run: `None` for a run
/// without a verifier that keeps them (none, `main`'s Wald) or one that
/// stopped before the engine ran.
pub(crate) fn record_sprt_stats(stats: Option<SprtStats>) {
    LAST_SPRT_STATS.set(stats);
}

/// Take, and clear, the SPRT statistics of the last two-view or PnP preset
/// run on this thread; `None` unless it ran a Chum-Matas, adaptive or
/// fast Wald SPRT verifier.
pub fn take_last_sprt_stats() -> Option<SprtStats> {
    LAST_SPRT_STATS.take()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_draft_reads_known_flags() {
        let f = parse_draft("verifier=cm08,sprt_term=corrected,fixed_draws,junk");
        assert_eq!(f.verifier, VerifierKind::ChumMatas);
        assert!(f.corrected_termination && f.fixed_draws);
        assert_eq!(
            parse_draft("verifier=asprt-timed").verifier,
            VerifierKind::AdaptiveTimed
        );
        assert_eq!(
            parse_draft("verifier=wald-fast").verifier,
            VerifierKind::WaldFast
        );
        let empty = parse_draft("");
        assert_eq!(empty.verifier, VerifierKind::None);
        assert!(!empty.corrected_termination && !empty.fixed_draws);
        assert_eq!(parse_draft("verifier=bogus").verifier, VerifierKind::None);
    }
}
