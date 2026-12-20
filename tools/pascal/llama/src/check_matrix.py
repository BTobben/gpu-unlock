from measure import *
for tag in sys.argv[1:]:
    assert tag in ('matrix','replica','validation')
    run(tag,'cuda',['./test18'],o/'checks'/(tag+'.txt'),limit=66,minfree=6000)
