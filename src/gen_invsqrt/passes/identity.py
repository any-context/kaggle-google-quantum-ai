from . import register


@register('identity', scope='stage')
def apply(lines, ctx, **opts):
    """No-op pass (framework smoke test)."""
    return list(lines)
