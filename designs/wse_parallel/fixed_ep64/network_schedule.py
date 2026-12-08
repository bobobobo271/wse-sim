"""Schedule edge-disjoint tree components independently, without new buffers.

This removes a software-wide common-window constraint only where no physical
directed link is shared. Each connected component retains Scheduler.tree's
existing conservative circuit, Calendar envelope and finite-credit rate bound.
There is no optimistic per-hop release or flit loop. The caller still receives
one join after every component has completed.
"""
from functools import lru_cache


def install_independent_tree_schedule(scheduler):
    """Opt in on one persistent Scheduler; leaves hardware and transfer intact.

    Routes must remain immutable for this instance. The bounded host cache stores
    only topology partition plans, never modeled data or completion times. Shared
    router nodes do not merge components: the current model arbitrates directed
    links independently, with endpoint SRAM/HBM work scheduled by the workload.
    """
    if getattr(scheduler, 'network_schedule_policy', None) == 'independent_tree_components':
        return scheduler
    original = scheduler.tree
    stats = {'calls': 0, 'partitioned_calls': 0, 'components': 0, 'max_components': 0}
    scheduler.network_schedule_policy = 'independent_tree_components'
    scheduler.network_schedule_stats = stats

    @lru_cache(maxsize=4096)
    def partition(pairs):
        roots = list(range(len(pairs)))
        owners = {}

        def root(i):
            while roots[i] != i:
                roots[i] = roots[roots[i]]
                i = roots[i]
            return i

        for i, (source, target) in enumerate(pairs):
            for edge in scheduler.route(source, target):
                other = owners.get(edge)
                if other is None:
                    owners[edge] = i
                else:
                    a, b = root(i), root(other)
                    if a != b:
                        # Canonical lowest input index makes ordering stable.
                        roots[max(a, b)] = min(a, b)
        groups = {}
        for i in range(len(pairs)):
            groups.setdefault(root(i), []).append(i)
        return tuple(tuple(group) for group in groups.values())

    def tree(messages, deps, name, *, broadcast=False, collective=False, distinct_sources=False):
        messages = tuple((a, b, n) for a, b, n in messages if n > 0)
        deps = tuple(deps)
        stats['calls'] += 1
        groups = partition(tuple((a, b) for a, b, _ in messages))
        stats['components'] += len(groups)
        stats['max_components'] = max(stats['max_components'], len(groups))
        if len(groups) <= 1:
            return original(messages, deps, name, broadcast=broadcast, collective=collective,
                            distinct_sources=distinct_sources)
        stats['partitioned_calls'] += 1
        completions = []
        parent = stats['calls']
        metadata = ('tree_parent_id', 'tree_component_index', 'tree_component_count')
        previous = {key: scheduler.context[key] for key in metadata if key in scheduler.context}
        try:
            for index, group in enumerate(groups):
                scheduler.context.update(tree_parent_id=parent, tree_component_index=index,
                                         tree_component_count=len(groups))
                completions.append(original(tuple(messages[i] for i in group), deps, name,
                                            broadcast=broadcast, collective=collective,
                                            distinct_sources=distinct_sources))
        finally:
            for key in metadata:
                scheduler.context.pop(key, None)
            scheduler.context.update(previous)
        return scheduler.join(name + '.all_components_ready', completions)

    scheduler.tree = tree
    scheduler.network_partition_cache_info = partition.cache_info
    return scheduler
