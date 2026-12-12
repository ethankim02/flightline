# Results on real flights (CrazyPAD)

`crazypad_flights.csv` has one row per flight of the CrazyPAD dataset: the
condition, which motors were changed, the steady-flight command ratios and the
scores from `flightline.real.crazypad`. `crazypad.json` is the summary the
README quotes. Both are written by `python scripts/crazypad.py`.

The raw logs are not in this repository. They are in
https://github.com/AerialRoboticsUUST/CrazyPAD (commit
5448265fa1bbb3ce983a73a9336cc6e887886360), described in

> Masalimov, K.; Muslimov, T.; Kozlov, E.; Munasypov, R. CrazyPAD: A Dataset
> for Assessing the Impact of Structural Defects on Nano-Quadcopter
> Performance. Data 2024, 9, 79. https://doi.org/10.3390/data9060079

The per-flight table is derived from that data, which is distributed under
the following licence:

```
MIT License

Copyright (c) 2022 Kamil Masalimov, Tagir Muslimov

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
