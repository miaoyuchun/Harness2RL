from fleetor.sandbox.local_sandbox import LocalSandbox


def get_paas_sandbox():
    """Lazy import to avoid pulling in env_sidecar_sdk when not needed."""
    from fleetor.sandbox.paas_sandbox import PaasSandbox
    return PaasSandbox


def get_openclaw_sandbox():
    """Lazy import to avoid pulling in pssdk when not needed."""
    from fleetor.sandbox.openclaw_sandbox import OpenClawSandbox
    return OpenClawSandbox


def get_docker_sandbox():
    """Lazy import to avoid pulling in docker/pyarrow deps when not needed."""
    from fleetor.sandbox.docker_sandbox import DockerSandbox
    return DockerSandbox


def __getattr__(name):
    factories = {
        "PaasSandbox": get_paas_sandbox,
        "OpenClawSandbox": get_openclaw_sandbox,
        "DockerSandbox": get_docker_sandbox,
    }
    if name not in factories:
        raise AttributeError(name)
    return factories[name]()
