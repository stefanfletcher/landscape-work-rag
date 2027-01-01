"""Choosing which matches count. Runs without any keys."""
from rag.answer import closest, good_enough, relevant


def match(path, score, kind="text", piece=1, text="words"):
    return {"path": path, "score": score, "kind": kind, "piece": piece, "text": text}


def test_weak_matches_are_left_out():
    matches = [match("a.txt", 0.70), match("b.txt", 0.60), match("c.txt", 0.50)]
    assert [m["path"] for m in relevant(matches)] == ["a.txt", "b.txt"]


def test_cost_uses_only_close_scores_for_the_same_work():
    jobs = [{"job_id": n, "score": s, "work_types": [w]} for n, s, w in
            (("a", 0.996, "Crown reduction"), ("b", 0.990, "Crown reduction"),
             ("c", 0.989, "Tree felling"), ("d", 0.973, "Crown reduction"))]
    assert [job["job_id"] for job in closest(jobs)] == ["a", "b"]
    assert closest([]) == []


def test_photo_matches_under_50_percent_are_not_shown():
    jobs = [{"score": 0.51}, {"score": 0.50}, {"score": 0.499}]
    assert good_enough(jobs) == jobs[:2]
