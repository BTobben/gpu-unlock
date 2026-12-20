from spec import test
for task,names in [('records','p8 fl3 fd3 p7 cuda sl3 sd3'),('code','cuda p7 fd3 fl3 p8 sd3 sl3')]:
    for name in names.split():test(task,name,1)
