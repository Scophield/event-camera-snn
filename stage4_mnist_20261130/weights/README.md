# Stage4 single-run weights

`stage4_weight.zip` contains the 60 "best" checkpoints saved by the original single-run
Stage4 CUDA scripts (`legacy/cuda_stage4/stage4_T*_vth*_epoch*_runbycuda.py`):

```
stage4_T{2,4,6}_vth{0.1,0.5,1.0,1.5,2.0}_epoch{2,4,8,16}_best_cuda.pt   (60 files)
```

Each is a `model.state_dict()`; it corresponds to one (T, vth, epoch) combination and
was saved at the best test-accuracy epoch of that single run.

Note: the 600-run grid search (`grid_search/`) did **not** save weights; its scripts
only recorded test accuracy. These checkpoints therefore belong to the earlier
single-run stage4 experiments, not to the 10-repeat grid.
