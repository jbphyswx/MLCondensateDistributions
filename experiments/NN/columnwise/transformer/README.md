We suspect that pointwise closures might in some way be lacking.
We would like to see here if a transformer architecture that takes the entire column as context and autoregressively rolls out a column is better (i assume surface up is best, though given cloud top contraints an argument could be made for a top down version or a cloud top down version. perhaps we should try both)


Steps

 1) get an example working
 2) trial both setups
 3) see if we can enforce any physical constraints into the underlying architecture somehow (ideally we do things in nondimenionalized spaces (using Buckingham Pi etc type stuff)) so it's stable and stuff but even beyond that maybe is posisble)



 Train and see how well we can get it to behave.


 In this we should separate out SwirlLM (due to it's T fractionation microphysics) from things like MOSAiC_AYiL, SOCRATES, EarthCARE, etc, and not lump everything into one giant training set. (depending on how far apart the other datasets are as well we should also try using them individually and jointly. we also need to figure out how to incorporate partial data, like earthcare for example which provides no usable temperature data, and w'qc' constraints that are weaker than what we might take from the LES, and how to use and weight appropriately. i'm not sure what the sota on this is.) we want a network that doesnt permanently take in a presence mask, but is just a normal network.

 I did some googling on this but there seem to be a lot of disjoint possiblities about how to handle this.

 essentially given one dataset with (a,b,c. -->z), and another with (b,c, -->z) we just need to learn how to train NN(a,b,c) --> such that there's no horribly imputed tax, or zero bias tax, etc and things work at runtime assuming all inputs are always available to the NN.


  physical constraints should include things like vertical integrals of flux tendenices equalling 0 (for free most cases if you predict the flux, but in case one ever tried a zero shot architecture like this, or say we expanded to N, enforcing physical N-q-r relations, or bounds on how correlated say q could be with say supersaturation to avoid overbunching or over desaturation of condesnate rich areas -- e.g. the condensate region should end up with less subsaturation than the condensate free region could be a constraint etc. really any constraint we just need machinery for the networks to respect physical constraints inherently ), etc. things like cauchy schwarz we get for free by predicting correlations.
  Also things like positive definiteness in correlations etc, i.e. in the cSigma style. I forget if we also do have the cSigma closures implemented here but could be good to see how things line up.




 some ideas from gpt:

""""
The main approaches are: (1) single imputation — estimate the missing c, e.g. ĉ = E[c|a,b], then train the ordinary full-input model fθ(a,b,c); (2) multiple/stochastic imputation — estimate p(c|a,b), draw multiple plausible c values, and average the resulting losses/predictions; this gives a principled Monte-Carlo interpretation of your old Gaussian-noise approach. A recent theoretical treatment is Josse et al., “On the consistency of supervised learning with missing values” (2024): https://link.springer.com/article/10.1007/s00362-024-01550-4 ; (3) jointly learned imputation + prediction — learn the missing-value transformation together with the downstream predictor rather than treating imputation as a separate preprocessing step; Le Morvan et al., “What’s a good imputation to predict with missing values?” (2021): https://arxiv.org/abs/2106.00311 ; (4) direct missingness-aware networks — give the network the observed values plus a missingness mask and learn the predictor directly; Le Morvan et al., “NeuMiss networks” (2020): https://arxiv.org/abs/2007.01627 ; (5) joint probabilistic/generative modeling — model the full joint distribution and integrate over unobserved variables in the observed-data likelihood; Mattei & Frellsen, “MIWAE: Deep Generative Modelling and Imputation of Incomplete Data Sets” (2019): https://proceedings.mlr.press/v97/mattei19a.html ; (6) distribution-free imputation such as optimal transport — learn imputations by matching the implied completed-data distribution to the observed distribution instead of assuming a simple parametric p(c|a,b); Muzellec et al., “Missing Data Imputation using Optimal Transport” (ICML 2020): https://proceedings.mlr.press/v119/muzellec20a.html ; (7) gradient-level approaches — directly construct estimators of the gradient under missing covariates rather than imputing them; Sportisse et al., “Debiasing Averaged Stochastic Gradient Descent to Handle Missing Values” (NeurIPS 2020): https://proceedings.neurips.cc/paper/2020/hash/972ededf6c4d7c1405ef53f27d961eda-Abstract.html ; and (8) heterogeneous-source / missing-modality learning — explicitly exploit datasets with different observed subsets, which is especially close to your case where one source has (a,b,c,d), another has (a,b,d), another perhaps (a,c,d), etc.; SMIL: https://ojs.aaai.org/index.php/AAAI/article/view/16330 ; ShaSpec: https://arxiv.org/abs/2307.14126 ; 2024 survey: https://arxiv.org/abs/2409.07825 . For your specific goal of producing one final fθ(a,b,c), I would look most closely at stochastic marginalization / task-aware imputation and the missing-covariate theory behind NeuMiss; the former is essentially “learn a distribution for the missing c, sample c, and train the full model against the observed d,” while the latter learns a transformation of partially observed inputs directly.
"""

most of these ar probably gross overkill or not appropraite for our cases, but we should think about deriving the optimal wayto do things


note top to bottom probably better propagates the true N_i distributoin for 2 moment( and even one moment given e.g. T) and sedimentation effect on correlation etc, bottom to top better propagates sfc coupling and things like that. Maybe we should also for columnwise be looking into multipass approaches (idk how this is canonically handled), or one shot full-column predictions (though idk how you take variable inputs). maybe that is an input later that like CNNs down or pools to some fixed input size but idk. it shouldnt end up tied to any one physical geometry. transformers at least have the full context for rollout, so we'd hope that some of this is accounted for, but still yeah. rollout from top prolly better propagates N_i and cloud top quantities and sedimentation down, and cloudtop instability, and rollout from btttom maybe better propagates surface coupling, etc. so whatever the columnwise arthicture, all these things need to be thought about.

We should try differnt transformer architectures, we can have just the direct 

input profile --> output at k, but it we can also try things like

(A U B[1..k]) --> B[k+1] type setups, where we do append previous states.

This could be done with just one previous state, in which i guess the architecture is more fixed and you would just need a boundary condition input for B[0]. But also rolling wit hthe full B[1..k] somehow, I need to look into how that is handled, i heard it's something like conditioned autoregression or something but architecturally i dont know how to set it up fully. we also need to pass dz info or something i presume.