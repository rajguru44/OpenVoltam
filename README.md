# OpenVoltam

OpenVoltam fits whole cyclic voltammograms, at all scan rates together, with one set of parameters. It reports E0, k0, the transfer coefficient, electrode area and double-layer capacitance, and compares five simple models of the electrode.

## Install

Python 3.9 or newer is needed.

    pip install -r requirements.txt

## Use

Run the self-test first. Every line should say PASS.

    python3 openvoltam.py --test

Try it on the example data:

    python3 openvoltam.py data/oil_0.04mL

Then use your own folder, with one CV file per scan rate (three or more; the prediction test needs six):

    python3 openvoltam.py "my CV folder" --conc 1.0 --D 6.7e-6

`--conc` is in mM and `--D` is in cm2/s. If you leave them out, 1 mM and 6.7e-6 are assumed, and the area is marked as not reliable.

Results are saved in `openvoltam_results/` as CSV files.

## Input files

- CHI text exports (`Potential/V, Current/A`) are read directly.
- Other text or CSV files need potential in V and current in A in the first two columns, and the scan rate in the file name, for example `sample 50 mV.csv`.

## Models

| Name | Meaning |
|---|---|
| `uniform` | one rate constant for the whole surface |
| `spread` | log10(k0) has a normal distribution over the surface |
| `resistance` | one rate constant plus uncompensated resistance |
| `leak` | one rate constant plus a sloping background |
| `spread+leak` | both |

## Files

| File or folder | Content |
|---|---|
| `openvoltam.py` | the program |
| `make_figures.py` | makes the figures of the paper (`pip install matplotlib` first) |
| `data/` | ferrocyanide voltammograms at carbon paste electrodes with 0.04, 0.05 and 0.06 mL of silicone oil, recorded in August 2011 at Kuvempu University, and single scans at 50 mV/s |
| `reference/` | curves calculated with ElectroKitty 1.0.11.7 for comparison |

In `data/oil_0.04mL`, the file named 700 mV was recorded at 600 mV/s, as its header says. The program reads the header.

## Limits

The model is for a one-electron reaction of a dissolved probe, with planar diffusion and equal diffusion coefficients. Adsorbed species, coupled chemical reactions and irreversible multi-electron reactions are not covered. A lower misfit does not prove that a model is right.

## Citation

A paper describing OpenVoltam is in preparation. Once it is published, please cite the paper. Its reference will be added here.

## Licence

The code is under the MIT licence.
