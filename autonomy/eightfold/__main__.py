"""Command line for Rin's job applications.

    python -m autonomy.eightfold search lockheed "systems engineer" --location California
    python -m autonomy.eightfold apply <job link> [<job link> ...] [--practice]
    python -m autonomy.eightfold signin lockheed|northrop
    python -m autonomy.eightfold sync [lockheed|northrop]   (read your applications and their status from the account)
    python -m autonomy.eightfold fit <job link>             (how one posting fits you, line by line)
    python -m autonomy.eightfold scout                      (one auto-apply check: find, score and queue matches)
    python -m autonomy.eightfold status
    python -m autonomy.eightfold stop [--now]              (stop applying after the current application, or right away)
    python -m autonomy.eightfold worker
    python -m autonomy.eightfold legal-name "Your Full Legal Name"
    python -m autonomy.eightfold answer "<question text>" "<answer>"
    python -m autonomy.eightfold accept-terms lockheed|northrop

The Control Center's Jobs page does all of this with buttons; these commands
exist for scripting and troubleshooting.
"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys

from autonomy.eightfold import api, facts
from autonomy.eightfold.store import STATES, ApplyStore
from autonomy.eightfold.tenants import TENANTS, tenant


def _root() -> Path:
    return Path(__file__).resolve().parents[2]


def _print_job(job) -> None:
    posted = datetime.fromtimestamp(job["posted_ts"]).strftime("%Y-%m-%d") if job.get("posted_ts") else "          "
    print(f"{posted}  {job['level']:<6} {job['title'][:62]:<62} {job['location'][:34]:<34} {job['job_url']}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m autonomy.eightfold", description="Rin job applications")
    commands = parser.add_subparsers(dest="command", required=True)
    find = commands.add_parser("search", help="search an employer's open jobs")
    find.add_argument("employer", choices=sorted(TENANTS))
    find.add_argument("query", nargs="?", default="")
    find.add_argument("--location", default="")
    find.add_argument("--pages", type=int, default=2)
    apply_command = commands.add_parser("apply", help="queue job links and apply now")
    apply_command.add_argument("links", nargs="+")
    apply_command.add_argument("--practice", action="store_true", help="fill the form but stop before Submit")
    apply_command.add_argument("--hidden", action="store_true", help="do not show the browser window")
    signin = commands.add_parser("signin", help="open a window to sign in to an employer")
    signin.add_argument("employer", choices=sorted(TENANTS))
    sync = commands.add_parser("sync", help="read which jobs your employer account has already applied to")
    sync.add_argument("employer", nargs="?", choices=sorted(TENANTS))
    fit_command = commands.add_parser("fit", help="score one posting against your degree, experience and interests")
    fit_command.add_argument("link")
    commands.add_parser("scout", help="look for new matching postings; queues them when auto-apply is on")
    commands.add_parser("status", help="show the queue")
    stop_command = commands.add_parser("stop", help="stop applying: after the current application, or right away with --now")
    stop_command.add_argument("--now", action="store_true")
    work = commands.add_parser("worker", help="process the queue until it is empty")
    work.add_argument("--hidden", action="store_true")
    name = commands.add_parser("legal-name", help="set the legal name Rin signs with")
    name.add_argument("name")
    answer = commands.add_parser("answer", help="save your answer to an application question")
    answer.add_argument("question")
    answer.add_argument("answer")
    terms = commands.add_parser("accept-terms", help="accept the certification text an employer showed")
    terms.add_argument("employer", choices=sorted(TENANTS))
    args = parser.parse_args(argv)
    root = _root()

    if args.command == "search":
        result = api.search(tenant(args.employer), args.query, args.location, pages=args.pages)
        print(f"{result['total']} open jobs match; showing {len(result['jobs'])} newest")
        for job in result["jobs"]:
            _print_job(job)
        return 0

    store = ApplyStore(root)
    if args.command == "status":
        counts = store.counts()
        print(f"In progress {counts['active']} | needs you {counts['needs_you']} | sent {counts['sent']}"
              f" (of which {counts['by_state'].get('already_applied', 0)} were already on your employer accounts)")
        for item in store.list(tuple(state for state in STATES if state != "already_applied"), limit=60):
            print(f"  {item['state']:<16} {item['employer']:<16} {(item['title'] or item['job_id'])[:56]:<56} {item['stage'] or item['detail']}")
            for question in item["questions"]:
                options = f"  [{' | '.join(question['options'][:8])}]" if question["options"] else ""
                print(f"      ? {question['label'][:110]}{options}")
        return 0
    if args.command == "stop":
        from autonomy.eightfold import launch
        if args.now:
            result = launch.stop_now(root)
            print("Stopped." + (f" {result['recovered']} job(s) went back in the queue or need a check." if result["recovered"] else ""))
        else:
            launch.stop_checks(root)
            launch.request_stop(root)
            print("Rin will stop after the application she is working on.")
        return 0
    if args.command == "legal-name":
        facts.set_legal_name(root, args.name)
        print("Saved. Rin will sign applications with that name.")
        return 0
    if args.command == "answer":
        facts.save_answer(root, args.question, args.answer)
        requeued = store.requeue(states=("needs_answers",))
        print(f"Saved. {requeued} waiting job(s) put back in the queue.")
        return 0
    if args.command == "accept-terms":
        pending = [text for item in store.list(("needs_terms", "needs_answers")) if item["tenant"] == args.employer
                   for text in item["terms"]]
        if not pending:
            print("No certification text is waiting for that employer.")
            return 0
        for text in dict.fromkeys(pending):
            print("-", text, "\n")
        if input("Type ACCEPT to accept this text and let Rin sign for you: ").strip() != "ACCEPT":
            print("Not accepted.")
            return 1
        facts.accept_terms(root, args.employer, list(dict.fromkeys(pending)))
        print(f"Accepted. {store.requeue(tenant_key=args.employer, states=('needs_terms',))} job(s) back in the queue.")
        return 0
    if args.command == "signin":
        from autonomy.eightfold.browser import sign_in
        from autonomy.eightfold.account import sync_applied
        ok = sign_in(root, tenant(args.employer), on_status=print,
                     on_signed_in=lambda page: sync_applied(page, tenant(args.employer), store))
        if ok:
            print(f"{store.requeue(tenant_key=args.employer)} waiting job(s) put back in the queue.")
        else:
            print("Sign-in was not completed.")
        return 0 if ok else 1

    if args.command == "sync":
        from autonomy.eightfold.account import sync_applied
        from autonomy.eightfold.browser import open_browser
        reached = 0
        with open_browser(root, headless=True) as page:
            for key in [args.employer] if args.employer else sorted(TENANTS):
                changed = sync_applied(page, tenant(key), store)
                if changed is None:
                    print(f"{tenant(key).employer}: not signed in, so its applications were not read.")
                    continue
                reached += 1
                total = sum(1 for item in store.list(limit=100000) if item["tenant"] == key and item["status"])
                print(f"{tenant(key).employer}: {total} application(s) on your account, {changed} new to Rin.")
        return 0 if reached else 1
    if args.command == "fit":
        from autonomy.eightfold import match
        from autonomy.eightfold.tenants import parse_job_url
        found, job_id = parse_job_url(args.link)
        posting = api.position(found, job_id)
        try:
            fit = match.evaluate(posting, match.load_criteria(root), root)
        except match.ModelUnavailable as error:
            print(error)
            return 1
        print(f"{posting['title']} - {posting['location']}\n{fit['summary']}")
        for line in fit["qualifications"]:
            print(f"  {'met    ' if line['met'] else 'NOT met'}  {line['text'][:90]}\n           {line['why']}")
        if fit["interest"] is not None:
            print(f"  interest {fit['interest']}%: {fit['interest_why']}")
        return 0
    if args.command == "scout":
        from autonomy.eightfold.scout import run_scout
        run_scout(root)
        return 0

    from autonomy.eightfold.worker import run_worker
    if args.command == "apply":
        queued = store.request([{"job_url": link} for link in args.links], practice=args.practice)
        for item in queued:
            print(f"{'queued' if item['queued'] else item['state']}: {item['job_url']}")
    summary = run_worker(root, headless=True if args.hidden else None)
    print(f"Done: {summary['submitted']} sent, {summary.get('already_applied', 0)} already applied, "
          f"{summary['needs_you']} need you, {summary['failed']} failed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
