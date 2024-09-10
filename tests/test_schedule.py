import torch

from loraflux.schedule import get_scheduler


def _opt():
    p = torch.nn.Parameter(torch.zeros(2))
    return torch.optim.SGD([p], lr=1.0)


def test_warmup_ramps_up():
    opt = _opt()
    sched = get_scheduler("linear", opt, num_warmup_steps=10, num_training_steps=100)
    lrs = []
    for _ in range(10):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    # monotonic non-decreasing during warmup
    assert all(b >= a - 1e-9 for a, b in zip(lrs, lrs[1:]))


def test_cosine_decays_to_zero():
    opt = _opt()
    sched = get_scheduler("cosine", opt, num_warmup_steps=0, num_training_steps=50)
    for _ in range(50):
        opt.step()
        sched.step()
    assert opt.param_groups[0]["lr"] < 1e-3


def test_constant_holds_after_warmup():
    opt = _opt()
    sched = get_scheduler("constant", opt, num_warmup_steps=5, num_training_steps=50)
    for _ in range(20):
        opt.step()
        sched.step()
    assert abs(opt.param_groups[0]["lr"] - 1.0) < 1e-9
