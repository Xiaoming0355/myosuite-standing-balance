"""Scale a policy's output: python src/scale_policy.py in.npz 0.5 out.npz"""
import os
import sys

from policy import load_checkpoint, save_checkpoint

if __name__ == "__main__":
    src, k, dst = sys.argv[1], float(sys.argv[2]), sys.argv[3]
    assert not os.path.exists(dst), "output exists"
    actor, critic, mean, std = load_checkpoint(src)
    w, b = actor[2]
    save_checkpoint(dst, [*actor[:2], (w * k, b * k)], critic, mean, std)
