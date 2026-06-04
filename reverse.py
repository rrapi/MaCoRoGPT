from typing import List, Dict, Set

def get_reverse_chain(all_components: List[str],
                      dependencies: List[List[str]],
                      target: str) -> List[str]:
    """
    Return all components that (directly or indirectly) the target depends on,
    i.e. follow dependency edges target -> deps -> deps_of_deps -> ...
    The result is ordered from furthest ancestor to nearest dependency.
    """
    # map component -> list of dependencies
    dep_map: Dict[str, List[str]] = {c: deps[:] for c, deps in zip(all_components, dependencies)}
    
    if target not in dep_map:
        return []  # target not present
    
    visited: Set[str] = set()     # nodes fully processed
    in_stack: Set[str] = set()    # nodes in current DFS stack (cycle detection)
    result: List[str] = []        # post-order list (includes target at end)

    def dfs(node: str):
        if node in visited:
            return
        if node in in_stack:
            # cycle detected; avoid infinite recursion
            return
        in_stack.add(node)
        for dep in dep_map.get(node, []):
            dfs(dep)
        in_stack.remove(node)
        visited.add(node)
        result.append(node)  # post-order append

    dfs(target)
    # result is post-order (children first). Remove the target itself and return the rest.
    final = [n for n in result if n != target]
    return final    # result in reverse (nearest dependency first) with final[::-1]

def merge_dependency_chains(all_components: List[str],
                            dependencies: List[List[str]], 
                            targets: List[str]) -> List[str]:
    """
    Merge multiple reverse dependency chains while preserving order and
    removing duplicates. Targets are included after their ancestors.
    """
    merged: List[str] = []
    
    for t in targets:
        chain = get_reverse_chain(all_components, dependencies, t) + [t]
        for c in chain:
            if c not in merged:
                merged.append(c)
    
    return merged

# # Example
# all_components = ['1','2','4','7']
# dependencies   = [[], [], ['2'], ['2']]

# print(get_reverse_chain(all_components, dependencies, '4'))  # -> ['1','2','4']

# print(merge_dependency_chains(all_components, dependencies, ['7', '4']))  # -> ['2', '7', '4']


def predict_next_component_candidates(all_components: List[str], 
                            dependencies: List[List[str]], 
                            assembled_components: List[str]) -> List[str]:
    """
    Returns a list of all components that are ready to be assembled next.
    A component is ready if it's not assembled and all its dependencies are met.
    """
    # Create the dependency map for easy lookup
    dep_map: Dict[str, List[str]] = {c: deps[:] for c, deps in zip(all_components, dependencies)}
    assembled_set = set(assembled_components)
    
    candidates = []
    
    for component in all_components:
        # 1. Skip if already assembled
        if component in assembled_set:
            continue
            
        # 2. Check if all dependencies are present in the assembled set
        deps = dep_map.get(component, [])
        if all(d in assembled_set for d in deps):
            candidates.append(component)
            
    return candidates

def select_best_candidate(candidates: List[str], valid_sequence: List[str]) -> str:
    # Pick the one that appears earliest in the pre-defined instruction sequence
    for component_id in valid_sequence:
        if component_id in candidates:
            return component_id
    return candidates[0] # Fallback

def get_target_deps(next_component_id, all_components, dependencies):
    try:
        # 1. Find the index of the ID (e.g., ID "4" is at index 2)
        idx = all_components.index(next_component_id)
        
        # 2. Get the list of prerequisite IDs from that index
        # Example: if idx is 4, returns dependencies[4] -> ["3"]
        return dependencies[idx]
    except ValueError:
        # If the ID isn't in the list
        return []
