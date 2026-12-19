"""Command-line entry point for the quick demonstration or full evaluation."""

import argparse
from multiprocessing import freeze_support

from .benchmark import run_benchmark


def main():
    parser = argparse.ArgumentParser(prog="python -m micnovelty")
    sub = parser.add_subparsers(dest="command", required=True)
    benchmark = sub.add_parser("benchmark", help="Run a paired held-out evaluation")
    benchmark.add_argument("--profile", choices=["quick", "full"], default="quick")
    benchmark.add_argument("--workers", type=int, default=1)
    benchmark.add_argument("--objective", choices=["generic", "opening"], default="generic",
                           help="Opening is an exploratory, physically targeted utility")
    benchmark.add_argument("--output", help="Results directory, default results/<profile>")
    benchmark.add_argument("--revision", action="store_true", help="Run the drift and acquisition comparison")
    external = sub.add_parser("external", help="Evaluate frozen PTO models on public PZT")
    external.add_argument("--input", default="data/external/pzt-1482091-Data.mat")
    external.add_argument("--selection", default="results/full-revision/selection.json")
    external.add_argument("--output", default="results/external")
    external.add_argument("--download", action="store_true", help="Fetch the verified Zenodo Data.mat")
    superpixels = sub.add_parser("superpixels", help="Compare grouped acquisition and follow-up checks")
    superpixels.add_argument("--profile", choices=["quick", "full", "coverage", "checks"], default="quick")
    superpixels.add_argument("--workers", type=int, default=1)
    superpixels.add_argument("--output", help="Defaults to results/<profile>-superpixels")
    adaptive = sub.add_parser("adaptive", help="Refine topographic groups using acquired spectra")
    adaptive.add_argument("--profile", choices=["quick", "full", "recheck"], default="quick")
    adaptive.add_argument("--workers", type=int, default=1)
    adaptive.add_argument("--output", help="Defaults to results/<profile>-adaptive")
    adaptive.add_argument("--reference", help="Frozen full-study protocol for recheck")
    kernels = sub.add_parser("kernels", help="Select and test GP kernels for GP + QC and SLICO")
    kernels.add_argument("--profile", choices=["quick", "full", "recheck"], default="quick")
    kernels.add_argument("--workers", type=int, default=1)
    kernels.add_argument("--output", help="Defaults to results/<profile>-kernels")
    kernels.add_argument("--reference", help="Frozen full-study protocol for recheck")
    cost = sub.add_parser("coverage-cost", help="Replay GP + QC until full discovery or certified saturation")
    cost.add_argument("--workers", type=int, default=4)
    cost.add_argument("--output", default="results/coverage-cost")
    cost.add_argument("--report-only", action="store_true", help="Render the figure from saved results")
    improvements = sub.add_parser("improvement-tests", help="Evaluate QC, novelty and acquisition against frozen data")
    improvements.add_argument("--profile", choices=["quick", "full"], default="full")
    improvements.add_argument("--workers", type=int, default=4)
    improvements.add_argument("--output", help="Defaults to results/improvement-tests[-quick]")
    improvements.add_argument("--pzt", help="Path to the verified public PZT Data.mat")
    refinement = sub.add_parser("refinement", help="Confirm amplitude-free QC and spent rejections on new seeds")
    refinement.add_argument("--profile", choices=["quick", "full"], default="full")
    refinement.add_argument("--workers", type=int, default=4)
    refinement.add_argument("--output", help="Defaults to results/refinement[-quick]")
    refinement.add_argument("--pzt", help="Path to the verified public PZT Data.mat")
    alerts = sub.add_parser("alert-cost", help="Re-score archived logs with a cost per novelty nomination")
    alerts.add_argument("--output", default="results/alert-cost")
    unseen = sub.add_parser("unseen-faults", help="Test the quality gate on fault families left out of training")
    unseen.add_argument("--profile", choices=["quick", "full"], default="full")
    unseen.add_argument("--workers", type=int, default=4)
    unseen.add_argument("--output", help="Defaults to results/unseen-faults[-quick]")
    args = parser.parse_args()
    if args.command == "alert-cost":
        from .alert_cost_study import run_alert_cost_study

        result = run_alert_cost_study(args.output)
        print(f"Alert-cost study saved to {args.output} ({result['episodes']} archived episodes)")
        return
    if args.command == "unseen-faults":
        from .unseen_fault_study import run_unseen_fault_study

        out = args.output or ("results/unseen-faults" if args.profile == "full" else "results/unseen-faults-quick")
        result = run_unseen_fault_study(out, args.profile, args.workers)
        print(f"Unseen-fault study saved to {out} ({result['episodes']} episodes)")
        return
    if args.command == "refinement":
        from .refinement_study import run_refinement_study

        out = args.output or ("results/refinement" if args.profile == "full" else "results/refinement-quick")
        result = run_refinement_study(out, args.profile, args.workers, args.pzt)
        print(f"Refinement study saved to {out}; promoted: {result['promoted'] or 'none'}")
        return
    if args.command == "improvement-tests":
        from .improvement_study import run_improvement_study

        out = args.output or ("results/improvement-tests" if args.profile == "full" else "results/improvement-tests-quick")
        result = run_improvement_study(out, args.profile, args.workers, args.pzt)
        print(f"Improvement tests saved to {out}; adopted candidate: {result['adopt']}")
        return
    if args.command == "coverage-cost":
        from .coverage_cost_report import make_coverage_cost_report

        if not args.report_only:
            from .coverage_cost import run_coverage_cost

            result = run_coverage_cost(args.output, args.workers)
            print(f"Full discovery in {result['complete']}/{result['episodes']} episodes")
        make_coverage_cost_report(args.output)
        print(f"Coverage-cost figure and report written to {args.output}")
        return
    if args.command == "kernels":
        from .kernel_study import run_kernels

        out = args.output or f"results/{args.profile}-kernels"
        result = run_kernels(out, args.profile, args.workers, reference=args.reference)
        if args.profile == "recheck":
            from pathlib import Path

            from .kernel_report import finalize

            protocol = Path(args.reference or "results/full-kernels/locked_protocol.json")
            decision = finalize(protocol.parent, out)["recommended"]
            print(f"Recommended structure and kernel: {decision['structure']} / {decision['kernel']}")
        print(f"Kernel results written to {out} ({result['test_episodes']} locked test episodes)")
        return
    if args.command == "adaptive":
        from .adaptive_study import run_adaptive

        out = args.output or f"results/{args.profile}-adaptive"
        result = run_adaptive(out, args.profile, args.workers, reference=args.reference)
        print(f"Adaptive results written to {out} ({result['test_episodes']} locked test episodes)")
        return
    if args.command == "superpixels":
        from .superpixel_study import run_superpixels

        out = args.output or f"results/{args.profile}-superpixels"
        report = run_superpixels(out, args.profile, args.workers)
        print(f"Superpixel results written to {out} ({report['episodes']} episodes)")
        return
    if args.command == "external":
        from .external import download, run_external

        if args.download:
            download(args.input)
        results = run_external(args.input, args.output, args.selection)
        print(f"External results written to {args.output} ({results['episodes']} episodes)")
        return
    suffix = "-revision" if args.revision else ("-opening" if args.objective == "opening" else "")
    out = args.output or f"results/{args.profile}{suffix}"
    report = run_benchmark(out, args.profile, args.workers, progress=lambda text: print(text, flush=True),
                           objective=args.objective, revision=args.revision)
    print(f"Results written to {out} ({report['runtime']['seconds']:.1f} s before rendering)")


if __name__ == "__main__":
    freeze_support()
    main()
