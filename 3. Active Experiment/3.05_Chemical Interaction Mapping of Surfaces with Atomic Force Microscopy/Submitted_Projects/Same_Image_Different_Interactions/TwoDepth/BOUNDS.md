# Why a pair of raw differential frequencies can bound a whole work band

## Source and receiver

The physical fixture is the passive induced-dipole construction. In Å and meV set t = z − 4, k = 0.8, j = 0.20 and 0.35, κ = 0.1335147195 Hz/(meV/Å²). A peak amplitude of 0.4 Å gives the semicircle average S of vertical curvature. For a unit semicircle random variable V write M(a,r)=E exp(−arV). Use s±=2k±j and
```
u_j = (k−j)/(k+j) · s−² M(.4,s−)/(s+² M(.4,s+))
φ = σ exp(−kt) sin(kx) + Σ_j [exp(−(k−j)t) cos((k−j)x)
                                 + u_j exp(−(k+j)t) cos((k+j)x)]
U = −100/z³ − 5 |∇φ|²
shift = κ S[∂zz U].
```
The odd terms cancel pointwise at z=4 and nominal aperture. The actual route has no measurement at this plane. This is an analytic equal-image constraint. The ordinary input table stores the full shift, including the common attraction and even field terms. Positive gain and the orbit-center interpretation of z are explicit conventions in this new implementation. The separate current column is a dummy exponential and cannot affect a decision.

The new grid uses 0.125 Å lateral spacing in x, three y planes (the field is invariant in y), and uniform 0.002 Å vertical spacing. Neither arm receives a special node at the shallower selected height. The coded grid includes the exact lateral rays and uses native point interpolation. Before use, an independently ordered interval sum checks every vertical knot along both rays and the two relevant HOME knots. The drive span along the path must stay below 6 Hz and the vertical slope below 100 Hz/Å. Both bounds include the linear interpolants. Each fixed XY hold has duration 0.72 s split across two commands.

Let p be phase, R amplitude ratio, J integral state, D=J+8p drive shift, ν table shift, B=2π and γ=30000π/2200. The ideal solver equations give R'=γ(cos p−R), p'=B(ν−D)−γ sin(p)/R, J'=300p. For the two roots h of h²−(8B+γ)h+300B=0 set X_h=J+hp/B. Then X_h'=h(ν+e−X_h) with e=γ(p−sin(p)/R)/B. For |p|≤.32, R lies between cos(.32) and one and |e|<.078 Hz. The difference of the two first-order responses has one impulse sign change. With an equilibrium start, its range gain to p is bounded by max B(exp(−λt)−exp(−μt))/(μ−λ)<.05079, λ<μ the two roots. The product with 6+2·.078 is below .32, closing the bound by continuation.

During a stationary target command, let m=max_h |X_h−ν_target| for the nominal interpolated table value. Then |p|≤2Bm/(μ−λ), |e|<.137m and the stage gives |ν−ν_target|≤120 exp(−t/.038)+10⁻⁸ Hz. The last term covers bracket snapping. The upper derivative satisfies m'≤−25m+64·120 exp(−t/.038)+μ·10⁻⁸. At a maximizing h the constant forcing contributes at most 10⁻⁸/(1−.137) after shifting m by that quantity. Thus m≤(6.078+64·120t)exp(−25t)+10⁻⁸/(1−.137). The ideal drive debit is below .151 mHz by branch.py. Numerical integration is separately checked on every actual endpoint by comparison to the continuous formula after blind prediction. This latter test includes interpolation, solver and pose errors together. It neither supplies a corrected observation nor proves a hardware error specification.

## Signed measures and common calibration

Put d=z−3.50, L=1.20, E_i(r)=exp(−r d_i). Let μ be a signed measure for the **registered** orbit-averaged target-minus-mirror curvature at the left endpoint. Assume support [0.8,2.4] Å⁻¹, total variation ≤115.532 meV/Å² and |y_i−κ∫E_i dμ|≤.021 Hz independently at all measured pairs. Only admitted ordinary drives give y. The continuous target is the endpoint chord minus the energy. Its kernel is
```
K(d,r) = [1 + d(exp(−rL)−1)/L − exp(−rd)]/r².
```
This inversion removes arbitrary affine energy. It gives a relative work contrast. It does not identify an absolute potential or an atomic component.

The registered-profile result corresponds to multiplier W=1. Also cover the following re-registration sensitivity in the same proof. Assume the underlying axial curvature contrast has the same exponential modes across the required extended orbit window. If the physical center is command plus δ and amplitude is a, each measured mode was multiplied by exp(−rδ)M(a,r). The work expressed at nominal height and 0.4 Å aperture has kernel W K with W=exp(rδ)M(.4,r)/M(a,r). Use **one common** a in [.396,.404] and δ in [−.005,.005] for all rays and depths. Their nominal values are included. The acquisition itself runs at nominal calibration. A changing transfer function or separate shifts require new bounds.

For witness w, outside point d and multiplier W, set F(r)=W(r)[K(w,r)−K(d,r)]. For any real coefficient vector c a lower bound on the witness advantage in meV is
```
c·y/κ − .021 ||c||₁/κ − 115.532 sup_r |F(r)−c·E(r)|.
```
This follows by the triangle inequality. The coefficient proposals minimize a gridded version of the last two charges. The design reads no field values, identities or physical reference responses. The coefficients were rounded to integer multiples of 10⁻¹² and frozen. No LP optimality is needed. Both bands and all comparison depths are evaluated on every tape.

## Continuous verification

K is the Laplace transform of the nonnegative Dirichlet Green function. Its integral is at most L²/8, hence for a difference of two such kernels the j-th rate derivative has magnitude at most Lʲ L²/4. The log derivatives of M are a tilted mean and variance of the bounded semicircle variable in the corresponding scale. Consequently W≤exp(.009·2.4)<1.022, |∂r log W|≤.81 and |∂rr log W|≤.4²+.404². The absolute second rate derivative of F is below 2. Also |∂aa W|≤2·2.4²·1.022<12 and |∂δδ W|≤2.4²·1.022<6. The rate grid spacing is .005. For each fixed vector c the rate interpolation cost is at most (2+L²||c||₁)·.005²/8.

Evaluate nine calibration vertices on two intervals per dimension. Interpolate the **actual work differences**, never the maximizing depth or the optimizer. For each comparison depth its lower bound at every vertex is known. Repeated linear interpolation costs at most (L²/4)(12·.004²+6·.005²)/8 per unit TV. The depth complement uses .005 Å intervals and the isolated endpoint. Since |∂dd K|≤1, its interpolation cost is at most 1.022·.005²/8 per unit TV. This also handles maxima at either cutpoint. All losses enter before the 1 µeV test.

The verifier uses integer interval arithmetic for exponentials, powers and the semicircle series. After packing at scale 10¹² it charges an additional 10⁻¹¹ for product and dot-product error. It rounds all aggregate penalties up and reported margins down. The forecast is conditional on the stated class. The separate model audit checks compatibility with the two authored fields and the independently determined true band after forecasts have been sealed.
