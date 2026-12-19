# Narration script

Spoken by the presenter. Each slide then holds silently so the figure can be read.

## Slide 1 (12.1 s spoken + 2.5 s pause): Cascade hunters (MICHack 2.3)

This is the cascade hunters challenge. This challenge looks at how different grid points, which are combinations of theoretical parameters for a simulation that generates dI/dV maps,

## Slide 2 (0.0 s spoken + 5.0 s pause): The task

(silent slide)

## Slide 3 (13.6 s spoken + 2.5 s pause): How it is scored

we try and classify predictions with near hits, where the theoretical parameters are essentially in a certain limit, and it's split into easy, medium, and hard tasks.

## Slide 4 (8.0 s spoken + 3.0 s pause): Approach

We generate 120,000 maps from the organizer simulator and then train a CNN on this.

## Slide 5 (22.9 s spoken + 4.0 s pause): Result: 1.000 on the public dev set

We were able to get 100 percent, we were able to predict 100 percent of the theory parameters essentially for the different simulated maps, and we were within all the near hits.

## Slide 6 (20.5 s spoken + 5.0 s pause): Limit: real samples

The challenge is that for real samples, there is not going to be a best matching grid point, probably. So this model that we built might break down for those points that are not near a grid point.

