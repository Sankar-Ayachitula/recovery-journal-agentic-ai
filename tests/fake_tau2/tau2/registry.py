from tau2.domains.retail.environment import Env


class _Registry:
    def get_env_constructor(self, domain):
        assert domain == "retail"
        return Env


registry = _Registry()
