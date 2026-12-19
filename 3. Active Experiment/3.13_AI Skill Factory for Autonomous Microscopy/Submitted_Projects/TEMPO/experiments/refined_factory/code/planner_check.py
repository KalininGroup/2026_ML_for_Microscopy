"""Validate a numeric planner before inserting it into the trusted simulator adapter."""
import ast,math,json,sys,signal
from pathlib import Path
ALLOWED=(ast.arguments,ast.arg,ast.If,ast.For,ast.Assign,ast.AugAssign,ast.Return,ast.Name,ast.Load,ast.Store,ast.Constant,ast.Tuple,ast.List,ast.Subscript,ast.Slice,ast.Call,ast.BinOp,ast.UnaryOp,ast.Compare,ast.BoolOp,ast.IfExp,ast.Add,ast.Sub,ast.Mult,ast.Div,ast.FloorDiv,ast.Mod,ast.USub,ast.UAdd,ast.Not,ast.And,ast.Or,ast.Gt,ast.GtE,ast.Lt,ast.LtE,ast.Eq,ast.NotEq,ast.In,ast.NotIn,ast.Break,ast.Continue)
FUNCS={f.__name__:f for f in (abs,len,range,int,float,round,sum,min,max,sorted,math.sqrt)}
def validate(src):
    tree=ast.parse(src)
    if len(tree.body)!=1 or not isinstance(tree.body[0],ast.FunctionDef):raise ValueError('Expected one function')
    f=tree.body[0]
    if f.name!='choose' or ast.unparse(f.args)!='xs, ys' or f.decorator_list or f.returns or getattr(f,'type_params',[]):raise ValueError('Use plain def choose(xs, ys)')
    if len(list(ast.walk(f)))>1300:raise ValueError('Planner too long')
    for n in ast.walk(f):
        if n is f:continue
        if not isinstance(n,ALLOWED):raise ValueError('Unsupported '+type(n).__name__)
        if isinstance(n,ast.Name) and (n.id.startswith('_') or n.id=='choose'):raise ValueError('Forbidden name')
        if isinstance(n,ast.Constant) and (type(n.value) not in (int,float,bool) or not abs(n.value)<=1e9): raise ValueError('Use finite numeric literals only')
        if isinstance(n,ast.Call) and (not isinstance(n.func,ast.Name) or n.func.id not in FUNCS or n.keywords): raise ValueError('Unsupported call')
        if isinstance(n,ast.Subscript) and isinstance(n.ctx,ast.Store):raise ValueError('Mutation forbidden')
        if isinstance(n,ast.For) and isinstance(n.iter,ast.Call) and n.iter.func.id=='range':
            if not all(isinstance(k,ast.Constant) and abs(k.value)<=64 or isinstance(k,ast.Name) or isinstance(k,ast.Call) and isinstance(k.func,ast.Name) and k.func.id=='len' for k in n.iter.args):raise ValueError('Use simple short ranges')
    return ast.unparse(tree)
def check(src):
    clean=validate(src)
    if any(isinstance(n,ast.Name) and n.id=="sqrt" for n in ast.walk(ast.parse(clean))):raise ValueError("Focus adapter does not support sqrt")
    ns={'__builtins__':FUNCS}
    exec(compile(clean,'<numeric planner>','exec'),ns)
    errors=[];frames=[]
    for true in range(-3000,3001,25):
        xs=[];ys=[]
        for _ in range(18):
            x,done=ns['choose'](xs[:],ys[:])
            if type(done)!=bool or type(x) not in (float,int) or not -3800<=x<=3800: raise ValueError('Invalid offset or flag')
            if done and len(xs)>=3:break
            if done or len(xs)>=17 or any(abs(x-v)<.01 for v in xs):raise ValueError(f'Duplicate or frame budget error at target {true}, history {xs}')
            xs.append(float(x));ys.append(.01+((x-true)/3000)**2)
        errors.append(abs(x-true));frames.append(len(xs))
    stats=dict(cases=len(errors),worst_nm=max(errors),frames=max(frames),failed=sum(e>=50 for e in errors))
    if stats['failed']:raise ValueError('Quadratic sweep failures '+str(stats))
    return clean,stats
if __name__=='__main__':
    signal.alarm(6)
    folder=Path(sys.argv[1])
    code=(folder/'proposal.txt').read_text().strip()
    if code.startswith('```python') and code.endswith('```'):code=code[9:-3].strip()
    clean,stats=check(code)
    (folder/'checks.json').write_text(json.dumps(stats))
    (folder/'tem_autofocus.py').write_text(Path('focus_template.txt').read_text().replace('# PLANNER',clean))
    print(stats)
