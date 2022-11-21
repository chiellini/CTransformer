# import other's package
import torch.backends.cudnn as cudnn

cudnn.benchmark = True # https://zhuanlan.zhihu.com/p/73711222 to accelerate the network
