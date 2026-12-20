from run import *
for task,seq in [('brood','s00 p00 nw3'),('markt','p00 nw3 s00'),('muziek','nw3 s00 p00')]:
    for w in seq.split():test(task,w)
