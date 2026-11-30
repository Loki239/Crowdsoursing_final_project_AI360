"""Функции рабочего пайплайна с параметрами итоговой конфигурации."""

from collections import defaultdict
from itertools import combinations
import math

"""Согласованные требования к рамкам для допуска и скрытого контроля."""

BBOX_IOU_THRESHOLD = 0.85
PRODUCTION_CONTROL_IOU_THRESHOLD = 0.75
MAX_BOXES_PER_PHOTO = 100

# Спорные контрольные кадры, снятые после проверки пилота и боевого пула.
RETIRED_CONTROL_PHOTO_IDS = frozenset({"765081679", "763785710"})
CONFIG = {'control_iou': PRODUCTION_CONTROL_IOU_THRESHOLD}
MIN_PILOT_PAIR_IOU = 0.50


def validate_box(value):
    if not isinstance(value, dict):
        raise ValueError("Рамка должна быть объектом")
    keys = ("left", "top", "width", "height")
    if any(k not in value for k in keys):
        raise ValueError("Нужны left, top, width, height")
    numbers = [value[k] for k in keys]
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in numbers):
        raise ValueError("Координаты должны быть конечными числами")
    left, top, width, height = numbers
    if left < 0 or top < 0 or width <= 0 or height <= 0:
        raise ValueError("Недопустимые координаты или размер")
    if left + width > 1 + 1e-9 or top + height > 1 + 1e-9:
        raise ValueError("Рамка выходит за изображение")
    return {k: float(value[k]) for k in keys}


def iou(first, second):
    a, b = validate_box(first), validate_box(second)
    dx = max(0, min(a["left"] + a["width"], b["left"] + b["width"]) - max(a["left"], b["left"]))
    dy = max(0, min(a["top"] + a["height"], b["top"] + b["height"]) - max(a["top"], b["top"]))
    intersection = dx * dy
    union = a["width"] * a["height"] + b["width"] * b["height"] - intersection
    return intersection / union if union > 0 else 0.0


def match_boxes(expected, proposed, threshold=BBOX_IOU_THRESHOLD):
    """Максимальное число взаимно однозначных пар, не жадный выбор IoU."""
    if not isinstance(threshold, (int, float)) or isinstance(threshold, bool) or not math.isfinite(threshold) or not 0 < threshold <= 1:
        raise ValueError("Порог должен быть от 0 (исключая) до 1")
    truth = [validate_box(x) for x in expected]
    prediction = [validate_box(x) for x in proposed]
    matrix = [[iou(a, b) for b in prediction] for a in truth]
    edges = [sorted((j for j, score in enumerate(row) if score >= threshold), key=lambda j: (-row[j], j)) for row in matrix]
    owner = {}

    def augment(t, seen):
        for p in edges[t]:
            if p in seen:
                continue
            seen.add(p)
            if p not in owner or augment(owner[p], seen):
                owner[p] = t
                return True
        return False

    for t in range(len(truth)):
        augment(t, set())
    pairs = sorted((t, p, matrix[t][p]) for p, t in owner.items())
    return {
        "pairs": pairs,
        "tp": len(pairs),
        "fp": len(prediction) - len(pairs),
        "fn": len(truth) - len(pairs),
    }


def evaluate_response(expected, response, threshold=BBOX_IOU_THRESHOLD):
    """Только оценка качества. Решения об оплате здесь не принимаются."""
    truth = [validate_box(x) for x in expected]
    if not isinstance(response, dict):
        return {"correct": False, "reason": "invalid_response"}
    status = response.get("status")
    if status in ("load_error", "needs_review"):
        return {"correct": False, "reason": status, "requires_review": True}
    if status not in ("annotated", "no_adults"):
        return {"correct": False, "reason": "invalid_status"}
    boxes = response.get("boxes")
    if not isinstance(boxes, list) or len(boxes)>MAX_BOXES_PER_PHOTO:
        return {"correct": False, "reason": "invalid_boxes"}
    if (status == "no_adults" and boxes) or (status == "annotated" and not boxes):
        return {"correct": False, "reason": "inconsistent_status"}
    try:
        result = match_boxes(truth, boxes, threshold)
    except ValueError:
        return {"correct": False, "reason": "invalid_boxes"}
    correct = result["fp"] == 0 and result["fn"] == 0
    return {"correct": correct, "reason": "correct" if correct else "boxes_mismatch", **result}


def suite_body(pool_id,page):
    return {'pool_id':pool_id,'overlap':page['overlap'],'infinite_overlap':False,
            'tasks':[{'input_values':{'phase':'production','batch':{
                'batch_id':page['batch_id'],'items':page['items']}}}],
            **({'unavailable_for':page['unavailable_for']} if page.get('unavailable_for') else {})}


def validate_existing_suite(suite,page):
    expected=suite_body(suite['pool_id'],page)
    if suite.get('infinite_overlap') or suite.get('overlap')!=page['overlap']:
        raise RuntimeError('Перекрытие страницы не соответствует бюджетному плану')
    if [t['input_values'] for t in suite.get('tasks',[])] != [t['input_values'] for t in expected['tasks']]:
        raise RuntimeError('Состав страницы изменён')
    if set(suite.get('unavailable_for',[]))!=set(expected.get('unavailable_for',[])):
        raise RuntimeError('Ограничения авторства страницы изменены')


def unpack_answers(assignment,phase):
    tasks=assignment.get('tasks') or []
    solutions=assignment.get('solutions') or []
    if len(tasks)!=1 or len(solutions)!=1:return None
    if tasks[0].get('input_values',{}).get('phase')!=phase:return None
    annotations=solutions[0].get('output_values',{}).get('annotations')
    return annotations.get('items') if isinstance(annotations,dict) else None


def assess_production(page,answers,controls,*, include_retired=False):
    if not isinstance(answers,list):return {'usable':False,'reason':'invalid_payload'}
    by_id={}
    for answer in answers:
        if not isinstance(answer,dict):return {'usable':False,'reason':'invalid_payload'}
        photo_id=str(answer.get('photo_id'))
        if photo_id in by_id:return {'usable':False,'reason':'duplicate_id'}
        by_id[photo_id]=answer
    if set(by_id)!={str(i['photo_id']) for i in page['items']}:
        return {'usable':False,'reason':'incomplete_or_foreign_ids'}
    control_id=page['control_id']
    retired=control_id in RETIRED_CONTROL_PHOTO_IDS and not include_retired
    uncertain_ids=[]
    for photo_id,answer in by_id.items():
        if retired and photo_id==control_id:continue
        status=answer.get('status')
        if status not in ('annotated','no_adults','needs_review'):
            return {'usable':False,'reason':'technical_or_uncertain'}
        boxes=answer.get('boxes')
        if not isinstance(boxes,list) or len(boxes)>MAX_BOXES_PER_PHOTO:return {'usable':False,'reason':'invalid_boxes'}
        if (status=='annotated' and not boxes) or (status=='no_adults' and boxes):
            return {'usable':False,'reason':'inconsistent_status'}
        if status=='needs_review':
            comment=answer.get('comment')
            if not isinstance(comment,str) or not comment.strip():
                return {'usable':False,'reason':'missing_uncertainty_comment'}
            uncertain_ids.append(photo_id)
        try:
            for box in boxes:validate_box(box)
        except ValueError:return {'usable':False,'reason':'invalid_boxes'}
    main_answers=[by_id[photo_id] for photo_id in page['main_ids'] if photo_id not in uncertain_ids]
    if retired:
        return {'usable':bool(main_answers),'reason':'retired_control','main_answers':main_answers,
                'uncertain_photo_ids':uncertain_ids}
    threshold=BBOX_IOU_THRESHOLD if include_retired else CONFIG['control_iou']
    scored=evaluate_response(controls[control_id]['boxes'],by_id[control_id],threshold)
    if not scored['correct']:return {'usable':False,'reason':'control_failed','control':scored}
    if uncertain_ids:
        return {'usable':bool(main_answers),'reason':'working_photo_needs_review','control':scored,
                'main_answers':main_answers,'uncertain_photo_ids':uncertain_ids}
    return {'usable':True,'reason':'control_passed','control':scored,
            'main_answers':main_answers}


def consensus(responses):
    # Голосуют разные исполнители. В результат попадает реальная рамка автора,
    # а не усреднение координат, способное обрезать крыло.
    unique={r['user_id']:r for r in responses}
    rows=list(unique.values())
    if not rows:return {'status':'pending','boxes':None,'support':0}
    best=None
    for row in rows:
        supporters=[];similarity=0
        for other in rows:
            if row['status']!=other['status']:continue
            matched=match_boxes(row['boxes'],other['boxes'],BBOX_IOU_THRESHOLD)
            if matched['fp']==0 and matched['fn']==0:
                supporters.append(other['user_id'])
                if other['user_id']!=row['user_id']:
                    similarity+=sum(p[2] for p in matched['pairs'])/len(matched['pairs']) if matched['pairs'] else 1
        # Среди согласующихся ответов выбираем ближайший к остальным.
        score=(len(supporters),similarity,row['assignment_id'])
        if best is None or score>best[0]:best=(score,row,supporters)
    _,selected,supporters=best
    enough=len(supporters)>=2
    return {'status':'agreement' if enough else 'single' if len(rows)==1 else 'disagreement',
            'boxes':selected['boxes'] if enough else None,
            'support':len(supporters),'supporter_ids':supporters,
            'count_disagreement':len({len(r['boxes']) for r in rows})>1,
            'selected_author_id':selected['user_id'] if enough else None}


def select_by_iou_sum(answers):
    """Выбрать реальный ответ с наибольшей суммой IoU внутри большинства."""
    unique = {answer['user_id']: answer for answer in answers}
    votes = defaultdict(list)
    for answer in unique.values():
        votes[(answer['status'], len(answer['boxes']))].append(answer)
    if not votes:
        return None
    majority = max(votes.values(), key=len)
    if len(majority) < 2 or len(majority) * 2 <= len(unique):
        return None
    if not majority[0]['boxes']:
        return None  # Согласие по пустым ответам обрабатывает consensus.

    scores = {answer['user_id']: 0.0 for answer in majority}
    comparisons = []
    supporting_pairs = defaultdict(list)
    for first, second in combinations(majority, 2):
        first_id, second_id = first['user_id'], second['user_id']
        matched = match_boxes(first['boxes'], second['boxes'], MIN_PILOT_PAIR_IOU)
        overlaps = [score for _, _, score in matched['pairs']]
        if len(first['boxes']) == 1:
            similarity = iou(first['boxes'][0], second['boxes'][0])
        else:
            similarity = sum(overlaps) / len(first['boxes'])
        scores[first_id] += similarity
        scores[second_id] += similarity
        comparisons.append({'author_ids': [first_id, second_id], 'iou': similarity})
        if matched['fn'] == matched['fp'] == 0:
            min_iou = min(overlaps)
            supporting_pairs[first_id].append((min_iou, similarity, second_id))
            supporting_pairs[second_id].append((min_iou, similarity, first_id))
    if not supporting_pairs:
        return None
    selected = max(
        (answer for answer in majority if answer['user_id'] in supporting_pairs),
        key=lambda answer: (scores[answer['user_id']], answer['assignment_id']),
    )
    selected_id = selected['user_id']
    min_iou, mean_iou, other_id = max(supporting_pairs[selected_id])
    return {
        'status': 'review_candidate',
        'boxes': selected['boxes'],
        'support': 2,
        'supporter_ids': [selected_id, other_id],
        'selected_author_id': selected_id,
        'min_pair_iou': min_iou,
        'mean_pair_iou': mean_iou,
        'pairwise_ious': comparisons,
        'iou_sums': scores,
    }
