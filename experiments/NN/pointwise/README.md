Normal pointwise NN training

Steps

 1) get an example working
 2) trial both setups
 3) see if we can enforce any physical constraints into the underlying architecture somehow (ideally we do things in nondimenionalized spaces (using Buckingham Pi etc type stuff)) so it's stable and stuff but even beyond that maybe is posisble)
 4) Try equation discovery (both general and based on established closure forms, and based on buckingham pi groups)



 Train and see how well we can get it to behave.


 In this we should separate out SwirlLM (due to it's T fractionation microphysics) from things like MOSAiC_AYiL, SOCRATES, EarthCARE, etc, and not lump everything into one giant training set. (depending on how far apart the other datasets are as well we should also try using them individually and jointly. we also need to figure out how to incorporate partial data, like earthcare for example which provides no usable temperature data, and w'qc' constraints that are weaker than what we might take from the LES, and how to use and weight appropriately. i'm not sure what the sota on this is.) imputation is one option but only sometimes possible or even plausible 


  I did some googling on this but there seem to be a lot of disjoint possiblities about how to handle this.

 essentially given one dataset with (a,b,c. -->z), and another with (b,c, -->z) we just need to learn how to train NN(a,b,c) --> such that there's no horribly imputed tax, or zero bias tax, etc and things work at runtime assuming all inputs are always available to the NN.

 physical constraints should include things like vertical integrals of fluxes equalling 0, etc. things like cauchy schwarz we get for free by predicting correlations.




 some ideas from gpt:

""""
The main approaches are: (1) single imputation — estimate the missing c, e.g. ĉ = E[c|a,b], then train the ordinary full-input model fθ(a,b,c); (2) multiple/stochastic imputation — estimate p(c|a,b), draw multiple plausible c values, and average the resulting losses/predictions; this gives a principled Monte-Carlo interpretation of your old Gaussian-noise approach. A recent theoretical treatment is Josse et al., “On the consistency of supervised learning with missing values” (2024): https://link.springer.com/article/10.1007/s00362-024-01550-4 ; (3) jointly learned imputation + prediction — learn the missing-value transformation together with the downstream predictor rather than treating imputation as a separate preprocessing step; Le Morvan et al., “What’s a good imputation to predict with missing values?” (2021): https://arxiv.org/abs/2106.00311 ; (4) direct missingness-aware networks — give the network the observed values plus a missingness mask and learn the predictor directly; Le Morvan et al., “NeuMiss networks” (2020): https://arxiv.org/abs/2007.01627 ; (5) joint probabilistic/generative modeling — model the full joint distribution and integrate over unobserved variables in the observed-data likelihood; Mattei & Frellsen, “MIWAE: Deep Generative Modelling and Imputation of Incomplete Data Sets” (2019): https://proceedings.mlr.press/v97/mattei19a.html ; (6) distribution-free imputation such as optimal transport — learn imputations by matching the implied completed-data distribution to the observed distribution instead of assuming a simple parametric p(c|a,b); Muzellec et al., “Missing Data Imputation using Optimal Transport” (ICML 2020): https://proceedings.mlr.press/v119/muzellec20a.html ; (7) gradient-level approaches — directly construct estimators of the gradient under missing covariates rather than imputing them; Sportisse et al., “Debiasing Averaged Stochastic Gradient Descent to Handle Missing Values” (NeurIPS 2020): https://proceedings.neurips.cc/paper/2020/hash/972ededf6c4d7c1405ef53f27d961eda-Abstract.html ; and (8) heterogeneous-source / missing-modality learning — explicitly exploit datasets with different observed subsets, which is especially close to your case where one source has (a,b,c,d), another has (a,b,d), another perhaps (a,c,d), etc.; SMIL: https://ojs.aaai.org/index.php/AAAI/article/view/16330 ; ShaSpec: https://arxiv.org/abs/2307.14126 ; 2024 survey: https://arxiv.org/abs/2409.07825 . For your specific goal of producing one final fθ(a,b,c), I would look most closely at stochastic marginalization / task-aware imputation and the missing-covariate theory behind NeuMiss; the former is essentially “learn a distribution for the missing c, sample c, and train the full model against the observed d,” while the latter learns a transformation of partially observed inputs directly.
"""

most of these ar probably gross overkill or not appropraite for our cases, but we should think about deriving the optimal wayto do things



We still need to figure out what different networks with what inputs we want to use. Claude made up some cloud fraction thing and seems to have baked it into source code and made up a bunch of network stuff baked into src code and seems to be doing its own thing making up nonsense expeirments nad claiming it's doing science instead of building architecture like it was told. for example it spent tons of stuff predicting cloud fraction for some reason when most models probably have a CF closure you could just input to your models inputs if you wanted a CF input. Also we may want networks tht have or dont have access to e.g. w3 or qt3 which may or may not be predicted.


in general for sure we would want qi-<other var> relations, ql are better constrained but similar, and we also want qr and qs relation providing networks for models that have those (particularly wrt w). maybe even one with combined qi+qs (maybe even ql+qr though that one perhaps less important) for less ice/snow split dependency, though still for integration with any model that gets dicey so perhaps we should limit our rabbitholing in that direction.