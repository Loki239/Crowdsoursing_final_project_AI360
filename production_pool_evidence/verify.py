"""Перепроверяет выгрузку боевого пула и выбор рамок. Требуется только Python 3."""

from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path

from pipeline import (
    PRODUCTION_CONTROL_IOU_THRESHOLD,
    RETIRED_CONTROL_PHOTO_IDS,
    assess_production,
    consensus,
    iou,
    select_by_iou_sum,
    validate_box,
    validate_existing_suite,
)


DATA = Path(__file__).resolve().parent / "data"


def require(condition, description):
    if not condition:
        raise ValueError(description)


def jsonl(filename):
    with (DATA / filename).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def index(rows, field):
    output = {row[field]: row for row in rows}
    require(len(output) == len(rows), f"Дубли в поле {field}")
    return output


def utc_timestamp(s):
    parsed = datetime.fromisoformat(s.replace("Z", "+00:00"))
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def effective_check(check):
    return check.get("review_result", check["result"])


def verify():
    pool = json.loads((DATA / "api_pool.json").read_text(encoding="utf-8"))
    suites = index(jsonl("api_task_suites.jsonl"), "id")
    pages = index(jsonl("local_page_plans.jsonl"), "task_suite_id")
    controls = index(jsonl("control_gt.jsonl"), "photo_id")
    assignments = index(jsonl("api_assignments.jsonl"), "answer_id")
    local_checks = index(jsonl("local_checks.jsonl"), "answer_id")
    handoff = index(jsonl("handoff_selections.jsonl"), "photo_id")
    main_ids = (DATA / "working_photo_ids.txt").read_text(encoding="utf-8").splitlines()

    require(pool["status"] == "CLOSED" and pool["last_close_reason"] == "COMPLETED", "Пул не завершён")
    require(len(suites) == 80 and suites.keys() == pages.keys(), "Неполный набор страниц")
    require(len(assignments) == 240 and assignments.keys() == local_checks.keys(), "Неполный набор ответов и проверок")
    require(len(main_ids) == len(set(main_ids)) == len(handoff) == 400, "Ожидается 400 рабочих фото")
    require(set(main_ids) == handoff.keys() and not (set(main_ids) & controls.keys()), "Ошибка состава выборок")
    require({pid for pid, row in controls.items() if row["retired"]} == RETIRED_CONTROL_PHOTO_IDS,
            "Расходятся списки снятых эталонов")

    planned_ids = Counter()
    counts_by_suite = Counter()
    workers_by_suite = defaultdict(set)
    raw_working_counts = Counter()
    work_for_aggregation = defaultdict(list)
    comparisons = Counter()
    final_control_replay = Counter()
    archive_vs_replay = Counter()
    control_example = defaultdict(list)

    for sid, suite in suites.items():
        page = pages[sid]
        require(suite["pool_id"] == pool["id"] and suite["overlap"] == 3 and not suite["infinite_overlap"],
                f"{sid}: требуется перекрытие 3")
        require(suite["remaining_overlap"] == 0, f"{sid}: перекрытие не исчерпано")
        require(page["upload_status"] == "confirmed", f"{sid}: неполное локальное подтверждение загрузки")
        validate_existing_suite(suite, page)
        require(len(suite["tasks"]) == 1 and not suite["tasks"][0].get("known_solutions"),
                f"{sid}: неожиданная структура задания")
        photo_ids = [str(item["photo_id"]) for item in page["items"]]
        require(all(set(item) == {"photo_id", "image"} for item in page["items"]), f"{sid}: неожиданный вход")
        require(len(photo_ids) == len(set(photo_ids)) == 6 and len(page["main_ids"]) == 5,
                f"{sid}: ожидается 6 разных фото")
        require(page["control_id"] in controls and set(photo_ids) == set(page["main_ids"]) | {page["control_id"]},
                f"{sid}: неверный контрольный кадр")
        control_item = next(item for item in page["items"] if str(item["photo_id"]) == page["control_id"])
        require(control_item["image"] == controls[page["control_id"]]["original_url"], f"{sid}: версия контроля")
        planned_ids.update(page["main_ids"])
    require(planned_ids == Counter(main_ids), "Рабочие фото должны встречаться по одному разу в плане")

    for aid, assignment in assignments.items():
        sid = assignment["task_suite_id"]
        page = pages[sid]
        check = local_checks[aid]
        require(assignment["status"] == "ACCEPTED", f"{aid}: итоговый статус")
        require(assignment["batch_id"] == page["batch_id"] == check["batch_id"], f"{aid}: идентификатор страницы")
        require(utc_timestamp(check["checked_at"]) >= utc_timestamp(assignment["submitted"]), f"{aid}: порядок событий")
        answers = index(assignment["answers"], "photo_id")
        require(set(answers) == {str(item["photo_id"]) for item in page["items"]}, f"{aid}: неполный ответ")
        counts_by_suite[sid] += 1
        workers_by_suite[sid].add(assignment["worker"])
        raw_working_counts.update(page["main_ids"])

        recalculated = assess_production(page, assignment["answers"], controls)
        final_control_replay[recalculated["reason"]] += 1
        page_control = page["control_id"]
        if "control" in recalculated:
            comparisons["compared"] += 1
            comparisons["matched" if recalculated["control"]["correct"] else "failed"] += 1
        effective = effective_check(check)
        if (recalculated["usable"], recalculated["reason"]) != (effective["usable"], effective["reason"]):
            archive_vs_replay[(effective["reason"], recalculated["reason"])] += 1

        eligible = effective["eligible_photo_ids"]
        require(len(set(eligible)) == len(eligible) and set(eligible).issubset(page["main_ids"]),
                f"{aid}: контроль или дубль попал в агрегацию")
        require(bool(eligible) == effective["usable"], f"{aid}: несогласованное архивное решение")
        for pid in eligible:
            answer = answers[pid]
            require(answer["status"] in {"annotated", "no_adults"}, f"{aid}: неопределённый голос")
            work_for_aggregation[pid].append({**answer, "user_id": assignment["worker"], "assignment_id": aid})
        reference = controls[page_control]["boxes"]
        response = answers[page_control]["boxes"]
        if len(reference) == len(response) == 1 and "control" in recalculated:
            control_example[sid].append({
                "answer_id":aid, "worker":assignment["worker"],
                "iou":round(iou(reference[0],response[0]),6),
                "control_passed":recalculated["control"]["correct"],
            })

    require(set(counts_by_suite) == set(suites) and set(counts_by_suite.values()) == {3}, "Число ответов по страницам")
    require(all(len(workers_by_suite[sid]) == 3 for sid in suites), "Ответы страницы принадлежат трём разным людям")
    require(raw_working_counts == {photo_id:3 for photo_id in main_ids}, "Число исходных ответов по кадрам")

    aggregation = Counter()
    manual_decisions = 0
    for pid in main_ids:
        candidates = work_for_aggregation[pid]
        current = consensus(candidates)
        if current["status"] == "disagreement":
            current = select_by_iou_sum(candidates) or current
        published = handoff[pid]
        require(current["status"] == published["aggregation"] and current["boxes"] == published["proposed_boxes"],
                f"{pid}: агрегация расходится с опубликованным предложением")
        final = published["handed_off_boxes"]
        for box in final:
            validate_box(box)
        if current["boxes"] is None:
            manual = published["manual_decision"]
            require(manual["status"] == ("annotated" if final else "no_adults") and manual["boxes"] == final,
                    f"{pid}: финальный ответ расходится с ручным решением")
            manual_decisions += 1
        else:
            require(current["boxes"] == final, f"{pid}: финальные рамки отличаются от выбранного ответа")
        aggregation[current["status"]] += 1

    example_id = next(sid for sid, values in control_example.items()
                      if len(values) == 3 and {v["control_passed"] for v in values} == {True,False})
    example_control = pages[example_id]["control_id"]
    summary = {
        "pool_id": pool["id"],
        "pool_default_overlap": pool["defaults"]["default_overlap_for_new_task_suites"],
        "real_task_suites": len(suites),
        "overlap_on_every_task_suite": 3,
        "distinct_workers_per_task_suite": 3,
        "workers_total":len({a["worker"] for a in assignments.values()}),
        "accepted_page_answers":len(assignments),
        "native_control_tasks":sum(bool(task.get("known_solutions")) for suite in suites.values() for task in suite["tasks"]),
        "control_references_prepared":len(controls),
        "retired_control_references":sorted(RETIRED_CONTROL_PHOTO_IDS),
        "control_placements":len(pages),
        "control_responses":len(assignments),
        "working_photos":len(main_ids),
        "raw_working_votes":sum(raw_working_counts.values()),
        "archived_local_checks":len(local_checks),
        "archived_checks_revised":sum("review_result" in check for check in local_checks.values()),
        "archived_effective_check_reasons":dict(Counter(effective_check(check)["reason"] for check in local_checks.values())),
        "quality_replay_with_final_policy":{
            "control_iou_threshold":PRODUCTION_CONTROL_IOU_THRESHOLD,
            "control_comparisons":dict(comparisons),
            "page_results":dict(final_control_replay),
            "changes_vs_archived_effective_check":[
                {"archived": before, "replay":after, "pages":count}
                for (before, after), count in sorted(archive_vs_replay.items())
            ],
        },
        "reproduced_working_aggregation":dict(aggregation),
        "working_photos_with_three_valid_votes":sum(len(work_for_aggregation[pid]) == 3 for pid in main_ids),
        "manual_working_decisions":manual_decisions,
        "example":{
            "task_suite_id":example_id, "batch_id":pages[example_id]["batch_id"],
            "control_photo_id":example_control,"image":controls[example_control]["original_url"],
            "control_iou_threshold":PRODUCTION_CONTROL_IOU_THRESHOLD, "answers":control_example[example_id],
        },
    }
    return summary


if __name__ == "__main__":
    print(json.dumps(verify(), ensure_ascii=False, indent=2))
