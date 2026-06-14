"""Rate limiter stub — limits disabled for local/agentic use."""


class _NoOpLimiter:
    def limit(self, *_args, **_kwargs):
        def decorator(view_func):
            return view_func

        return decorator


def get_limiter():
    return _NoOpLimiter()
