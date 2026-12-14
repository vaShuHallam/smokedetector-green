"""Command line: python -m esgproof GRAPH.json CLAIMS.json [--config FILE] [--json]"""

from __future__ import annotations

import argparse

from . import assess, load_claims, load_config, load_graph


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="esgproof", description="Assess ESG claims against an evidence graph.")
    ap.add_argument("graph")
    ap.add_argument("claims")
    ap.add_argument("--config")
    ap.add_argument("--json", action="store_true", help="print the full assessment as JSON")
    args = ap.parse_args(argv)

    result = assess(load_claims(args.claims), load_graph(args.graph), load_config(args.config))
    if args.json:
        print(result.model_dump_json(indent=2))
        return

    print(f"Report {result.report_id}: {result.verdict.value.upper()}  "
          f"(ESG-KAS {result.esg_kas:.2f}, coverage {result.coverage:.0%})")
    print(f"  {result.verdict_reason}\n")
    for p in result.proofs:
        codes = ",".join(r["code"] for r in p.reasons) or "-"
        print(f"[{p.claim_id}] {p.label.value:<12} {codes:<8} w={p.weight:.2f}  {p.span}")
        for r in p.reasons:
            print(f"      {r['code']} {r['name']}: {r['detail']}")


if __name__ == "__main__":
    main()
