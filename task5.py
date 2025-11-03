import numpy as np

# Distance matrix between cities
d = np.array([
    [0, 10, 12, 11, 14],
    [10, 0, 13, 15, 8],
    [12, 13, 0, 9, 14],
    [11, 15, 9, 0, 16],
    [14, 8, 14, 16, 0]
])

# Parameters
iteration = 100
n_ants = 5
n_citys = 5

e = 0.5      # evaporation rate
alpha = 1    # pheromone factor
beta = 2     # visibility factor

# Calculate visibility: 1/d(i,j)
visibility = 1 / d
np.fill_diagonal(visibility, 0)

# Initialize pheromone matrix
pheromone = 0.1 * np.ones((n_citys, n_citys))

# Initialize route array: each ant will build a tour of n_citys + 1
route = np.ones((n_ants, n_citys + 1), dtype=int)

for ite in range(iteration):
    route[:, 0] = 1  # start at city 1 (index 0)

    for i in range(n_ants):
        temp_visibility = visibility.copy()
        for j in range(n_citys - 1):
            current_city = int(route[i, j]) - 1  # city index

            temp_visibility[:, current_city] = 0  # don't revisit
            visited = route[i, :j+1] - 1

            probs = np.zeros(n_citys)

            for k in range(n_citys):
                if k not in visited:
                    pher = pheromone[current_city, k] ** alpha
                    vis = visibility[current_city, k] ** beta
                    probs[k] = pher * vis

            total = np.sum(probs)
            if total == 0:
                next_city = np.random.choice([k for k in range(n_citys) if k not in visited]) + 1
            else:
                probs = probs / total
                next_city = np.random.choice(np.arange(1, n_citys + 1), p=probs)

            route[i, j + 1] = next_city

        # Add last unvisited city
        visited = set(route[i, :-1])
        unvisited = list(set(range(1, n_citys + 1)) - visited)
        if unvisited:
            route[i, -1] = unvisited[0]
        else:
            route[i, -1] = 1  # fallback in case all visited

    # Evaluate distance cost for each ant
    route_opt = np.array(route)
    dist_cost = np.zeros((n_ants, 1))

    for i in range(n_ants):
        s = 0
        for j in range(n_citys):
            from_city = int(route_opt[i, j]) - 1
            to_city = int(route_opt[i, j + 1]) - 1
            s += d[from_city, to_city]
        # Return to start
        s += d[to_city, 0]
        dist_cost[i] = s

    # Find best route in this iteration
    dist_min_loc = np.argmin(dist_cost)
    dist_min_cost = dist_cost[dist_min_loc]
    best_route = route_opt[dist_min_loc, :]

    # Evaporate pheromones
    pheromone *= (1 - e)

    # Add new pheromones
    for i in range(n_ants):
        for j in range(n_citys):
            from_city = int(route_opt[i, j]) - 1
            to_city = int(route_opt[i, j + 1]) - 1
            delta = 1.0 / dist_cost[i]
            pheromone[from_city, to_city] += delta
            pheromone[to_city, from_city] += delta  # if bidirectional

# Final Output
print("Route of all ants at the end:")
print(route_opt)
print()
print("Best path found:", best_route)
print("Cost of the best path:", int(dist_min_cost[0]))
