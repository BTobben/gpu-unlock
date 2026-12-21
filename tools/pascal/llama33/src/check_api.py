from measure import *
for tag in sys.argv[1:]:
    key=tag.split('-')[0]
    target=o/'checks'/('api-'+tag+'.json')
    run('api-'+tag,'cuda',[sys.executable,src/'api.py',tag],target,limit=66,minfree=6000)
    assert json.loads(target.read_text())==json.loads((o/'checks'/('api-'+key+'-stock.json')).read_text())
