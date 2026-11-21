# Own code (analysis only). Exec'd by base_mliston.build(tag_hook=True) inside the mliston kit's component.py
# 'full' branch (globals there: b, V7, inst). Adds '@enter:/@exit:' INFO_TAG markers around the decoder stages,
# the same wraps as the kit's own 'fulltag' analysis mode, but on the production (fullnp, 889-qubit) build.
# INFO_TAG ops do not change the gates; base_mliston checks the tag-stripped ops against 3c03fa53.
def _wrap(mod, name, tag):
    f = getattr(mod, name)
    def g(builder, *args, **kw):
        b.info_tag(f'@enter:{tag}'); r = f(builder, *args, **kw); b.info_tag(f'@exit:{tag}'); return r
    setattr(mod, name, g)
def _wrap_m(obj, name, tag):
    f0 = getattr(obj, name)
    def g(*args, **kw):
        b.info_tag(f'@enter:{tag}'); r = f0(*args, **kw); b.info_tag(f'@exit:{tag}'); return r
    setattr(obj, name, g)
_wrap_m(inst['ext'], 'prefix', 'extract_fwd'); _wrap_m(inst['ext'], 'closing', 'extract_ret')
_wrap(V7, 'emit_key_prefix', 'key_fwd'); _wrap(V7, 'emit_key_closing', 'key_ret')
_wrap(V7.NewOuter, 'emit_prefix', 'conversion_fwd'); _wrap(V7.P.Finish, 'emit_prefix', 'finish_fwd')
_wrap(V7.Adaptive, 'emit_scan', 'scan'); _wrap(V7.P.Finish, 'emit_closing_keep_inverse', 'finish_ret')
_wrap(V7.P.Seam, 'outer_closing_with_inverse', 'conversion_ret')
