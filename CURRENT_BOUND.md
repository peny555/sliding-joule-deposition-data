# Frozen electrical graph with simultaneous bulk and interfacial changes

Scope. This is an estimate on the last *electrical* update, at the pre-update temperature of each volume, not an additional electrothermal solve. The graph of active couplings, applied current, nodal temperature, geometry and both terminals stay fixed. The old edge resistance matrix \(r\) is diagonal with positive entries. Current units are normalized to 1 A. The dimensional current equals the unit flow fraction times the end-of-step supply current. The unit-current loss coefficients are expressed in ohms. The symmetry-reduced graph uses twice each half-area.

### A change of the flow

Write the changed resistance matrix as \(r'=A+D\) with \(a r\le A\le b r\), \(0<a\le b\), and a nonnegative extra series resistance \(D\) on the normal contact paths. At contact \(j\), \(D_e\le b k_j r_e\), \(k_j=\lambda_j/(0.2\,\mu{\rm m})\), since the original discrete normal path has two equal 0.2 µm half thicknesses. For the material example the electrical law is allowed to vary between its original value and the NBS value at each temperature in 1450–1850 K, with original values elsewhere. A series sum of positive half-edge contributions preserves the multiplier bounds. The surface length scale is a parameter of the comparison and is not measured in the sliding apparatus.

Let \(x,y\) be exact unit flows in the old and changed graphs. Their difference \(h=y-x\) is divergence free at every node including the two terminals. Put \(n=\|h\|_r\), \(\|x\|_r^2\le R_+\), \(m=(a+b)/2\), \(d=(b-a)/2\). The old voltage gradient gives \(h^T r x=0\), the new one \(h^T(A+D)y=0\). Then
\[
m n^2=-h^T(A-mr)y-h^T D(x+h)
\le d n\sqrt{R_+ +n^2}+x^TDx/4 .
\]
The second term follows by completing the square. For the archived flow \(w\), \(P_j\) bounds its energy in the normal links at contact j, and \(\epsilon\ge\|w-x\|_r\) is from the old unit resistance enclosure, \(\epsilon^2=P+R_+-2U\) with loss \(P=w^Trw\) and supply voltage \(U\). Thus
\[
x^TDx\le 4v=b(\sqrt{\textstyle\sum_j k_jP_j}+\epsilon\sqrt{\max_j k_j})^2.
\]
An upper bound on the changed resistance is \(bR_++4v\) from the old exact flow. Write \(C=2mv+d^2R_+\). A bound \(H\) on \(n\) is given by
\[
 H^2=(C+\sqrt{C^2-4abv^2})/(2ab).
\]
This follows by squaring for \(mn^2\ge v\). At \(n^2=v/m\) the quadratic is nonpositive, so the upper root also covers the other case.

### A plate test function

Orient all WS current edges from the wire into the plate. Let B and O be the active WS edges within and outside the band. The sum over them is 1 on each exact unit flow, even if the effective contact occupies only a subset of the bearing surface. Write \(G_B,G_O\) for the sums of old WS conductances \(G_e=1/r_e\). Define \(c_e=1_{e\in O}-G_O/(G_B+G_O)\) on the active WS cut and zero elsewhere. Let \(g^2=\sum G_ec_e^2=G_BG_O/(G_B+G_O)\), \(\hat q=\sum_O w_e-G_O(\sum_{\rm WS}w_e-1)/(G_B+G_O)\). Then \(|\sum_O x_e-\hat q|\le g\epsilon\).
 
For any scalar nodal test field \(\psi\), write \(\nabla\psi\) for its head value minus its tail value on an oriented edge. On the exact flow difference, \(\sum_O h_e=c^T h=(c-\nabla\psi)^T h\). Therefore
\[
  |\sum_O y_e-\hat q|\le g\epsilon+H\sqrt{\textstyle\sum_{e\ {\rm all}}G_e(c_e-\nabla_e\psi)^2}.
\]
Only the second term can use this replacement since w has a small residual. Here the sign convention for the gradient is the plate potential minus the wire potential on a WS edge. It may be the negative of the voltage drop used to form a current. Both conventions annihilate a divergence-free difference. No electrical problem is solved to choose \(\psi\). Project \(c\) onto the adjacent plate cell i by \(p_i=\sum_{e\to i}G_ec_e/\sum_{e\to i}G_e\) on active WS edges, zero if none. Use \(u p_i,v_2 p_i\) in the first and second plate layers (0.4 µm each) and zero elsewhere. Let \(S=\sum_{\rm WS}G_e p_{i(e)}^2\). Let L bound \(\sum G_{ij}(p_i-p_j)^2\) over in-plane neighbour edges of either layer and Z bound \(\sum G_{ij} p_i^2\) across one pair of consecutive layers among the first three, using the geometric conductances divided by the lower alloy resistivity limit 1.5718 µΩ m on the allowed range. All areas are doubled, including the WS areas. The trial field vanishes far from the contact and on the third and deeper layers. There are no extra plate connections to nonzero test nodes.
\[
g_{\rm tr}^2\le g^2-2uS+(S+L+Z)u^2-2Zuv_2+(L+2Z)v_2^2.
\]
The right side has minimum \(g^2-uS\) at \(u=S/(S+L+Z-Z^2/(L+2Z))\), \(v_2=Zu/(L+2Z)\). This is an upper bound on the squared norm for this choice. No continuum or thermal error estimate follows from it.

### Inputs and residual allowance

In the stored discretisation all numerical edge currents are differences of the same computed nodal voltage multiplied by their conductances. A residual correction was applied to the voltages before taking these differences. There was no subsequent current balancing. The resistance of a mirrored edge is the resistance of one half divided by two. The injected current in one half is 0.5 A. Include the bottom connection to the grounded terminal in the graph. For the incidence matrix \(B\), choose the edge orientation from higher to lower potential. With this sign convention
\[
 r w=B^T\varphi,\qquad
 x^T r w=(Bx)^T\varphi=\varphi_{\rm supply}-\varphi_{\rm ground}=U .
\]
In this identity \(x\) is the exact unit solution. It does not require \(w\) to have zero interior residual. It gives \(\|x-w\|_r^2=P+\|x\|_r^2-2U\). Let \(i_{\rm g}\) be the numerical ground current and \(l\) the sum of absolute current imbalances over the non-ground nodes, including the supply. Remove paths originating or ending at residual nodes. Because the flow is a potential gradient there are no directed cycles carrying positive flow. At least \(i_{\rm g}-l>0\) of the flow from the supply remains. Normalise this subflow to 1 A. Its dissipation is at most \(P/(i_{\rm g}-l)^2=R_+\). In particular the upper estimate does not assume that a flux correction is available at every node. The lower estimate \(R_- = U^2/P\) follows from the same identity. Use \(\epsilon^2=(P-U)^2/P+R_+-R_-\) to avoid subtracting large nearly equal terms. The data table gives \(R_-\), \(R_+\), \(\epsilon\), \(P_{\rm WS}\), \(P_{\rm RW}^{+}\), \(g\) and \(\hat q\) separately.

The code uses the WS electrical mask at the last update and the plate and wire temperatures at the preceding update. The two arrays are joined by material cell identifier. They cannot be aligned by array offset because the moving footprint can introduce or remove facets. The normal electrical resistance is \(0.2(\rho_{\rm wire}+\rho_{\rm plate})/A\) in ohms with resistivities in µΩ m, thickness in µm and mirrored area in µm². The nominal Y band extends 51.5625 µm in either axial direction from the electrode centre. At these two endpoints the two sets of WS facets touch disjoint sets of plate cells. Thus \(S=g^2\). If both groups touch a single cell the weighted projection still works but \(S\) may be smaller. Only the energy upper estimate uses the minimum resistivity. The original WS conductances and field power use the two local values.

### Values for checking the calculation

| Travel increment (µm) | \(g^2\) (S) | L (S) | Z (S) | u | \(v_2\) | \(g_{\rm tr}\) upper estimate (S¹ᐟ²) |
|---:|---:|---:|---:|---:|---:|---:|
|1.5625|217.911844|61.015485|240.928252|0.527720|0.234204|10.144724|
|0.78125|218.981855|61.592207|243.236478|0.526576|0.233699|10.181908|

Use the two scales G_100 and M_100 in `tables/cell_scales.csv` with the scaled RW value in each case. The WS caps on electrical excess length per side are about 77.05 and 261.52 nm. The RW cap is about 5.60 nm. These values were derived from separate constriction calculations on solids. The added resistance excludes the already resolved normal resistance. It is never added to the heat balance of the archived solution.

The alternative bulk curves use Cezairliyan, McClure and Taylor (1977), DOI 10.6028/jres.081A.014, p. 253, Table 2 and Eqs. (1)–(2). For each piece of a conductor at 1450–1850 K, bound the ratio of the alternative resistivity to the original one, including 1 for unchanged pieces. Between table points both tabulated curves are linear. Their ratio is monotone or constant on each shared linear interval. The table gives \(a=1\), \(b\) about 1.082670. For the fitted quadratic law the extrema include the roots of the derivative of the ratio. This gives \(a=1\), \(b\) about 1.082571. The range is the envelope of a specific property substitution. It is not a bound on the error of the material law. The code also reports the local adiabatic current action \(\int j^2\,dt=\rho_m\int c_p/\rho_{\rm e}\,dT\) using reference densities of 4428 and 4422 kg/m³ and no diffusion or phase change. That comparison does not enter the current bound.

At 16.90 A the net current across the nominal band falls below the 12.87975 A reference if the net fraction outside the band exceeds \(1-14.4\sqrt{0.8}/16.90\). For the NBS table and the smaller excess length, the two-layer bound gives 0.260402 and 0.263352, compared with 0.175289 and 0.178329 from the interface alone. The table and the larger scale give 0.166461 and 0.169199. These last two bounds leave the sign undecided. They do not establish a reversal. The comparison is to a scalar cap. The 0.78125 µm calculation has no matching lower-cap history. The highest upper estimate for the required voltage across all combinations tested is below 1.31 V, within the 10 V ceiling at this current.

These bounds hold for the specified networks. No temperature is updated. A change in accumulated Joule heat, a change in connectivity, the physical size of a hot junction or the quality of a deposit cannot be inferred from this electrical comparison.

### A measurable difference at the model terminals

The last calculation uses the same perturbations for the terminal voltage of each Y circuit at 16.90 A. For each stored update the conductance map and its temperatures are frozen separately. Current is supplied between the roller terminal and the plate ground. There is no lead or instrument impedance.

The ratios between the NBS table interpolation and the original law lie between 1 and 1.082670 when unchanged edges are included. Each edge either stays unchanged or increases in resistance. The old trial potential therefore supplies a lower bound, \(V_- = I U^2/P\), where \(U\) and \(P\) are respectively the archived unit-current voltage and electrical loss. The old exact unit current gives \(V_+= I(bR_+ + 4v)\) as derived above. The voltage difference of interest is **R minus P**. In this paragraph the *rule* P and the electrical loss \(P\) have separate meanings.

At a given position the minimum of the two lower bounds for R must exceed the maximum of the two upper bounds for P for the intervals to separate in that direction. This comparison allows the two calculations to use different integration steps and takes the full specified change in resistance on P even when R is unchanged. The reverse order is checked separately. Common positions use exact stored values. No interval interpolation enters the counts.

| Contact scale | Lower R at the end (V) | Upper P at the end (V) | Lower gap at the end (mV) | R above P out of 49 | P above R out of 49 |
|---|---:|---:|---:|---:|---:|
| G_100 | 1.326463 | 1.282413 | 44.050 | 14 | 0 |
| M_100 | 1.326463 | 1.305581 | 20.882 | 7 | 0 |

Entries are rounded for comparison. With M_100 the bounds separate only over the last seven common positions, from 84.375 through 93.75 µm. The first thermal disagreement already occurred at 32.8125 µm on the original step and at 31.25 µm on the shorter one. Overlap is inconclusive. These calculations do not imply a detection threshold, prediction lead time or an identifiable contact law in an experiment. A change in resistance throughout the thermal history could change the states being compared.

