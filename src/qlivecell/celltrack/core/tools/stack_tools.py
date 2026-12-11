import numpy as np


def construct_RGB(R=None, G=None, B=None, order="XYC"):
    stack = R
    if R is None:
        stack = G
        if G is None:
            stack = B
            if B is None:
                raise Exception("provide a valid stack")

    if R is None:
        stackR = np.zeros_like(stack)
    else:
        stackR = R
    if G is None:
        stackG = np.zeros_like(stack)
    else:
        stackG = G
    if B is None:
        stackB = np.zeros_like(stack)
    else:
        stackB = B

    if order == "XYC":
        stackR = stackR.reshape((*stackR.shape, 1))
        stackG = stackG.reshape((*stackG.shape, 1))
        stackB = stackB.reshape((*stackB.shape, 1))

        IMGS = np.append(stackR, stackG, axis=-1)
        IMGS = np.append(IMGS, stackB, axis=-1)
    elif order == "CXY":
        stackR = stackR.reshape((1, *stackR.shape))
        stackG = stackG.reshape((1, *stackG.shape))
        stackB = stackB.reshape((1, *stackB.shape))

        IMGS = np.append(stackR, stackG, axis=0)
        IMGS = np.append(IMGS, stackB, axis=0)
    return IMGS
