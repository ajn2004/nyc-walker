# nyc-walker
a simulation on walking around nyc

# Problem
The ideal path between two points in nyc may not take into account average street crossing dynamics.

# idea 
we're building effectively a markov model of a walker between to points in nyc (upper east side specifically.

We want to model the optimal path by time as we cycle between several different traffic light patterns, and walking speeds. At each intersection we want to determine what is the best amount of time to wait for a light change versus turning on the corner.

I think we'll want to model each intersection as having a walk_x or walk_y dictating which direction is available to a pedestrian.We can start with a square grid, where we'll be able modify the grid spacing later. we can then be able to select two intersections and then run a series of simulations to see what the path times come out to be thus giving us an average ranking of which path is the shortest path through the grid without knowing what you'll run into.
