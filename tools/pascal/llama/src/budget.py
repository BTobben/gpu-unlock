from run import *
for i,seq in enumerate((tasks,tasks[::-1],tasks[2:]+tasks[:2]),1):
    for task in seq:
        test(task,'nb3',i)
        if i==1:test(task,'sb3')
