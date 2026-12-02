# seminar-cse-opinf

Code for my seminar on operator inference. It compares OpInf with
the intrusive Galerkin reduced models on a few small examples.

## Setup

```
pip install -r requirements.txt
```

## Files

- `utils.py`: shared helpers
- `running_example.py`: small 3 state example, Galerkin vs OpInf
- `verification.py`: checks OpInf recovers the known coefficients of a small quadratic system
- `heat.py`: heat equation, errors for training and test parameters
- `burgers.py`: Burgers equation, same comparison with a quadratic term
- `reprojection.py`: operator error with projected vs reprojected trajectories
- `reactor.py`: reactor model, finds the Hopf bifurcation

## Run

Each script is run on its own,

```
python heat.py
```

They print the results and the plot scripts save pdf figures to a `figures`
folder in this directory.
