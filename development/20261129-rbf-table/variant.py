"""Compose the new RBF path with an existing, unchanged V3 network factory.

Call make_network(base_factory, ..., rbf_mode='online'/'table') in separate
processes with identical model/state/inputs. There are no calls at import.
The caller must select this worktree's src before importing the factory.
"""
def make_network(base_factory, *args, rbf_mode="table", intervals=1024, backend="auto", **kwargs):
    if rbf_mode not in ("online", "table"):
        raise ValueError("rbf_mode must be online or table")
    network = base_factory(*args, **kwargs)
    if rbf_mode == "table":
        from ictc_o2_hp import install_v3_rbf_table
        table = install_v3_rbf_table(network.model, lower=0.05, intervals=intervals, backend=backend)
        network.identity['radial_basis_execution'] = table.table_info()
    else:
        network.identity['radial_basis_execution'] = dict(mode="original online GaussianSmearing")
    return network
