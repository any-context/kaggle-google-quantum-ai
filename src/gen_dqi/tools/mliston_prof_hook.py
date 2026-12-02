# Own code (analysis only). An own layer for base_mliston.build(layers=[this file], name='prof'): it is exec'd in the
# globals of the kit's component.py at the start of the production 'full' branch (names: b, V7, inst, a, sys, json).
#
# What it does: while V7.emit runs, every call of a Python function of the generator (kit, Syed's builder, exec'd
# sources; not the standard library, not numpy) is bracketed by two INFO_TAG ops '>ID' / '<ID' in the circuit, so that
# gen_dqi.tools.call_profile can charge every Toffoli of the output file to the function that emitted it.
# INFO_TAG ops do not change the gates. To bound the number of tags, a function is tagged at most _LIMIT times per
# epoch (an epoch = the span between two stage boundaries); calls beyond that are charged to the caller, and the
# full call counts are written to OUT/prof_names.json so that the profile can say how much was sampled.
# Every call of accumulate_product (the bilinear product emitter) is also bracketed by 'P<seq>' / 'p<seq>' and its
# operand wire ids are written to OUT/prof_products.json (for the census of products that could share a kernel).
# Stage boundaries: the same five wraps as mliston_tag_hook.py that fire in the production build
# ('@enter:NAME' / '@exit:NAME' tags), each of which also starts a new epoch.
_LIMIT = int(__import__('os').environ.get('GEN_DQI_PROF_LIMIT', '1500'))
_ids, _names, _total, _tagged, _stack, _epoch = {}, [], {}, {}, [], [0]
_prods, _pstack = [], []     # every accumulate_product call: [seq, epoch, left ids, right ids, target ids, terms]
_skip = tuple(p for p in {sys.prefix, sys.base_prefix, sys.exec_prefix} if p) + ('<frozen',)


def _prof(frame, event, arg):
    if event == 'call':
        co = frame.f_code
        if co.co_name == 'accumulate_product':
            fl = frame.f_locals
            seq = len(_prods)
            tm = fl.get('terms')
            _prods.append([seq, _epoch[0], [q.id for q in fl['left']], [q.id for q in fl['right']],
                           [q.id for q in fl['target']], 42 if tm is None else len(tm)])
            b.info_tag('P%d' % seq)
            _pstack.append(seq)
        i = _ids.get(co)
        if i is None:
            fn = co.co_filename
            if fn.startswith(_skip):
                i = -1
            else:
                i = len(_names)
                _names.append('%s|%s:%d' % (co.co_qualname, fn.rsplit('/', 1)[-1], co.co_firstlineno))
            _ids[co] = i
        if i < 0:
            _stack.append(-1)
            return
        key = (i, _epoch[0])
        _total[key] = _total.get(key, 0) + 1
        n = _tagged.get(key, 0)
        if n < _LIMIT:
            _tagged[key] = n + 1
            b.info_tag('>%d' % i)
            _stack.append(i)
        else:
            _stack.append(-1)
    elif event == 'return':
        if frame.f_code.co_name == 'accumulate_product' and _pstack:
            b.info_tag('p%d' % _pstack.pop())
        if _stack:
            i = _stack.pop()
            if i >= 0:
                b.info_tag('<%d' % i)


def _stage(obj, name, tag, method):
    f0 = getattr(obj, name)

    def g(*args, **kw):
        _epoch[0] += 1
        b.info_tag('@enter:' + tag)
        r = f0(*args, **kw)
        b.info_tag('@exit:' + tag)
        _epoch[0] += 1
        return r
    setattr(obj, name, g)


_stage(inst['ext'], 'prefix', 'extract_fwd', True)
_stage(inst['ext'], 'closing', 'extract_ret', True)
_stage(V7, 'emit_key_prefix', 'key_fwd', False)
_stage(V7, 'emit_key_closing', 'key_ret', False)
_stage(V7.Adaptive, 'emit_scan', 'scan', False)
_emit0 = V7.emit


def _emit(*args, **kw):
    sys.setprofile(_prof)
    try:
        return _emit0(*args, **kw)
    finally:
        sys.setprofile(None)
        del _stack[:]
        (a.out / 'prof_names.json').write_text(json.dumps(dict(
            limit=_LIMIT, names=_names,
            total=[[i, e, n] for (i, e), n in sorted(_total.items())],
            tagged=[[i, e, n] for (i, e), n in sorted(_tagged.items())])))
        (a.out / 'prof_products.json').write_text(json.dumps(_prods))


V7.emit = _emit
