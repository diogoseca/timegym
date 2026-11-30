# Examples

Each example is a forecasting job on real public data, from the first model to
a decision, with TimeGym in the loop: what we tried first, what TimeGym showed,
and what we changed. The numbers are what came out when the notebook ran,
including the places where the plan we started with did not hold.

A [tutorial](tutorials.md) explains one tool. An example shows a job done, and
links to the tutorials for the tools it uses.

<div class="grid cards example-gallery" markdown>

-   [![Units short against leftover stock for four forecasters; the smoothing curve is lowest](images/examples/store-sales.png)](../examples/store-sales.ipynb)

    **[Weekly shop sales: from forecast to stock order](../examples/store-sales.ipynb)**

    *Demand and operations*

    A gift shop restocks 30 products every four weeks, and the usual regression
    loses to a plain average. The scorecard shows why and points to a simpler
    forecaster, which leaves a quarter fewer units out of stock.

    Data: two years of orders from a UK online shop. Runs in about 15 seconds.

-   [![Two bar charts for five forecasters; the one that always says zero has the lowest average error and serves none of the demand](images/examples/spare-parts.png)](../examples/spare-parts.ipynb)

    **[Spare parts: the best score goes to a forecast of zero](../examples/spare-parts.ipynb)**

    *Demand and operations*

    On car parts that sell a few times a year, the lowest average error belongs
    to a forecast of zero for every part. Scores recorded side by side, one of
    them in the parts counter's own terms, and the scorecard show which
    forecaster keeps parts on the shelf.

    Data: monthly sales of 314 car parts, 1998 to 2002. Runs in about 10 seconds.

-   [![December sales of a souvenir shop in five years as bars, with three forecasts made at the end of each September; the straight line fitted in units falls to half of the last two bars, and the same line fitted in logarithms stays close](images/examples/christmas-order.png)](../examples/christmas-order.ipynb)

    **[The Christmas order: five Decembers cannot pick the forecaster](../examples/christmas-order.ipynb)**

    *Demand and operations*

    A souvenir shop orders its Christmas stock in September and has five
    Decembers to test a forecaster on. One argument moves a straight line
    from the worst forecast to level with the best. Two forecasters then
    tie, and five Decembers cannot choose. Generated shops with a known
    kind of growth show what each choice costs and how much to order on
    top of the forecast.

    Data: monthly sales of a souvenir shop in Queensland, 1987 to 1993. Runs in about 20 seconds.

-   [![One day of calls per half hour: the forecast made the evening before runs well below the calls that came, and the forecast made again at 10:00 lies between the two](images/examples/call-center.png)](../examples/call-center.ipynb)

    **[Call center staffing: forecast again at ten o'clock](../examples/call-center.ipynb)**

    *Demand and operations*

    A bank's call center plans its agents half hour by half hour. A forecast
    made the evening before is no better than one made two weeks ahead, until
    it looks at how yesterday went. The calls taken by 10:00 improve the rest
    of the day again, if the morning is weighed and not taken at face value.
    And "last week" found by counting rows is 18% worse than by date.

    Data: calls per half hour on 164 working days of 2003. Runs in about 15 seconds.

-   [![A bar for each of 20 train stations showing how much smaller the weekend miss is when the forecaster is told the day's weather: 24% at the top, more than 10% at twelve stations, and below zero at two](images/examples/station-riders.png)](../examples/station-riders.ipynb)

    **[Train station riders: what is the weather worth, at best?](../examples/station-riders.ipynb)**

    *Demand and operations*

    Before building a feed of weather forecasts, hand the forecaster the
    weather that really came: no forecast can beat that. At 20 Chicago
    train stations it takes under 2% off the miss on weekdays and 8% on
    weekends, 24% at one station and nothing at two. "Tomorrow like today"
    keeps half of the weekend gain. Same cases, same scoring, one table
    added.

    Data: daily riders at 20 Chicago train stations with the day's weather, 2011 to 2016. Runs in about 20 seconds.

-   [![Two curves of the miss four weeks ahead: learning the week from all the history is 28% worse than from one year, and the miss without a season is nearly double the miss with three years of it](images/examples/daily-births.png)](../examples/daily-births.ipynb)

    **[Daily births: how much history should a forecast learn from?](../examples/daily-births.ipynb)**

    *Demand and operations*

    A forecaster of daily births learns the week and the season from the
    past. Learned from all the history, the week is 28% worse than from the
    last year, because the week itself changed. The season wants three
    years or more. A generated week with a change at a known date shows
    the same turn where the truth is known. The same runs give the miss
    from one week ahead to thirteen.

    Data: births in the United States by day, 1969 to 1988. Runs in about 20 seconds.

-   [![Average miss by weekday for three forecasters; copying yesterday is far worse on Mondays and Saturdays](images/examples/electricity-demand.png)](../examples/electricity-demand.ipynb)

    **[Tomorrow's electricity demand: let the worst days say what is missing](../examples/electricity-demand.ipynb)**

    *Energy and environment*

    A day-ahead forecast goes from a 345 to a 223 megawatt miss in three
    rounds, each prompted by asking which days went wrong: first the weekday,
    then public holidays. What is left points at the weather, which the data
    does not contain.

    Data: half-hourly demand in Victoria, Australia, 2014. Runs in about 15 seconds.

-   [![The 90% range for each day's energy from two forecasts with the same half-hour ranges: the one from whole days is wide and holds most days, the one from shuffled half hours is a narrow band that two days in three fall outside](images/examples/solar-farm.png)](../examples/solar-farm.ipynb)

    **[Solar farm output: a range for every half hour is not a range for the day](../examples/solar-farm.ipynb)**

    *Energy and environment*

    Two forecasts of a solar farm's next day give the same range for every
    half hour and score the same to the last digit. Asked for the day's
    energy, one range holds on 84% of days and the other on 33%: it depends
    on whether a forecast keeps whole days together. TimeGym scores sampled
    forecasts for the whole day at once, and generated series with a known
    answer show when the gap opens.

    Data: half-hourly output of an Australian solar farm, 2019 to 2020. Runs in about 15 seconds.

-   [![Width of a 90% range and how often it held, by month, with and without a log transform](images/examples/river-flow.png)](../examples/river-flow.ipynb)

    **[River flow: checking the range, not only the forecast](../examples/river-flow.ipynb)**

    *Energy and environment*

    A 90% range for a river's flow holds 94% of the time, yet it is as wide in
    August as in the spring melt and dips below zero. One argument repairs it
    for ordinary days. On the days the river rises fast, the run shows it
    cannot be trusted.

    Data: daily flow of the Saugeen River, Ontario, 1950 to 1979. Runs in about 50 seconds.

-   [![Brier score for rain tomorrow in Sydney: four forecasters of our own, and the weather service's forecast issued the day before, which is far ahead](images/examples/rain.png)](../examples/rain.ipynb)

    **[Will it rain tomorrow? Score the forecast you already have](../examples/rain.ipynb)**

    *Energy and environment*

    The best of four forecasters of our own beats "it rains one day in three"
    by 11%. The forecast the weather service had already published beats it by
    53%, and still beats ours from five days out. The same run shows why the
    forecaster that is right most often has the worst score.

    Data: daily rain and the official chance of rain in Sydney, 2015 to 2017. Runs in about 10 seconds.

-   [![How much each of seven cities cuts the miss on Sydney's high when added to the table, by days ahead; Melbourne most for tomorrow, Perth most for later, Darwin below zero](images/examples/daily-temperature.png)](../examples/daily-temperature.ipynb)

    **[Tomorrow's temperature: which city should Sydney watch?](../examples/daily-temperature.ipynb)**

    *Energy and environment*

    Adding Melbourne's temperatures to the table cuts the miss on tomorrow's
    high in Sydney by 14%. Perth helps most two and three days out, and Darwin
    makes the forecast worse. Two cities give what all eight give. Each test
    is one more column, on the same days, with an interval for the gain.

    Data: daily highs in eight Australian cities, 2015 to 2017. Runs in about 25 seconds.

-   [![The regression's average miss at each of 24 monitors against the share of hours the monitor was silent; on the filled table the miss falls to zero as the silence grows, on measured days it does not](images/examples/air-quality.png)](../examples/air-quality.ipynb)

    **[Tomorrow's air in London: the gaps someone filled in for you](../examples/air-quality.ipynb)**

    *Energy and environment*

    On a table with its gaps filled in, every forecast of London's fine
    particles looks about a fifth better than it is, and the three monitors
    that reported nothing all winter come out as the easiest to forecast.
    TimeGym will not cut a case through an empty cell, and the cases it keeps
    show which scores were earned against readings nobody took.

    Data: hourly fine particles at 24 London monitors, winter 2017 to 2018. Runs in about a minute.

-   [![Admissions with flu in 21 states in two winters and the forecasts made four weeks before: both forecasts trail the season by about a month and stay far below each peak](images/examples/flu-season.png)](../examples/flu-season.ipynb)

    **[Flu season: the calendar knows the rhythm, not the peak](../examples/flu-season.ipynb)**

    *Chaotic but partly predictable*

    A forecaster that learns flu's season from earlier winters is well ahead
    in the one winter that kept to the usual week, and the worst of four in
    the two that came late. Four weeks before a peak, no forecaster saw more
    than 62% of it. Generated seasons that repeat show the forecaster is
    built right, and telling it the week of the peak shows what is missing.
    A check with nonsense in the weeks hospitals did not have to report
    caught a forecast that read one.

    Data: weekly hospital admissions with flu in 21 US states, 2022 to 2026. Runs in about 15 seconds.

-   [![Average miss by years ahead for four forecasters; the regression leads for two years, then matches the rule that copies one cycle back](images/examples/sunspots.png)](../examples/sunspots.ipynb)

    **[The sunspot cycle: how far ahead is a forecast worth making?](../examples/sunspots.ipynb)**

    *Chaotic but partly predictable*

    Over eleven years ahead, a regression ties with "the same as eleven years
    ago". Split by years ahead, it is almost twice as good for next year and
    adds nothing from the third. The scorecard shows how little room an
    irregular cycle leaves a cleverer model.

    Data: yearly sunspot numbers, 1700 to 1988. Runs in about 15 seconds.

-   [![A grid of gains by the month a forecast is made and the months ahead: the blue area ends in a staircase where the forecast month becomes May](images/examples/el-nino.png)](../examples/el-nino.ipynb)

    **[El Niño: how far ahead depends on the month you ask](../examples/el-nino.ipynb)**

    *Chaotic but partly predictable*

    A backtest says a regression on the Southern Oscillation Index is worth
    using for seven months ahead. Sorted by the month each forecast was made
    in, the kept run says something else: nothing gets across April, and a
    forecast that does not have to is still ahead nine months out. Earlier
    years and generated series with no seasons show it is not luck.

    Data: the monthly Southern Oscillation Index, 1900 to 2005. Runs in about 20 seconds.

-   [![Paired bars for four forecasters: on any day all are off by a factor of about 1.5; three days into a jump the last three days are off by 3.8 and the four-week average by 2.3](images/examples/traffic-jump.png)](../examples/traffic-jump.ipynb)

    **[A traffic jump: is this the new normal?](../examples/traffic-jump.ipynb)**

    *Web and product*

    On ordinary days, following the last three days is as good as anything
    and a four-week average is the worst. Three days into a jump the order
    turns over, and the usual backtest cannot show it: jumps are 0.2% of its
    days. Most jumps fade, so a forecaster that learns the fade from earlier
    jumps beats all four. Two weeks later the ordinary order is back.

    Data: daily views of 136 Wikipedia pages, 2015 to 2017. Runs in about 35 seconds.

-   [![Days short by weeks of lead time for three forecasters: the four-week average climbs from 8% to 36%, last year's copy stays between 10% and 15%, and the copy that is one day off stays near 23%](images/examples/site-capacity.png)](../examples/site-capacity.ipynb)

    **[Site capacity: which forecast still works four weeks ahead?](../examples/site-capacity.ipynb)**

    *Web and product*

    Two forecasters of a site's page views are level when they forecast next
    week. Booked four weeks ahead, which is the job, one leaves the site
    short on 28% of days and the other on 13%, and spare capacity sized on
    next week's forecasts gives 24% of days short where the aim was 5%. A
    generated weekly cycle catches a one-day slip before any of it.

    Data: daily page views of a textbook site, 2018 to 2022. Runs in about 10 seconds.

-   [![The days each model input uses; the smoothed price reaches three days past the day being forecast](images/examples/bitcoin.png)](../examples/bitcoin.ipynb)

    **[Bitcoin: finding out you have nothing](../examples/bitcoin.ipynb)**

    *Finance*

    A first backtest calls the direction of tomorrow's price right on 79% of
    days. Run through TimeGym, where a model only ever gets the past, it does
    no better than always saying "up".

    Data: daily Bitcoin price, 2010 to 2021, used from 2014 on. Runs in about 15 seconds.

-   [![Share of each year's weeks that fell inside a 90% range, 1970 to 2015; the range built from all history drops to 56% in 1974 and 60% in 2008, the one built from the last 26 weeks never falls under 77%](images/examples/sp500.png)](../examples/sp500.ipynb)

    **[The S&P 500 next week: the direction and the size are different questions](../examples/sp500.ipynb)**

    *Finance*

    None of the four forecasters tried calls next week's direction better than
    always saying "up". The size of the move can be forecast: a 90% range built
    from the last 26 weeks held on 89% of all weeks and 85% of the weeks of
    2008, and never under 77% in a year, while one built from all of history
    held on 60% of the weeks of 2008. The same weeks in random
    order show the gain comes from the market, not the code.

    Data: the S&P 500 index week by week, 1950 to 2015. Runs in about 85 seconds.

-   [![Six yearly forecasts from a random forest, each staying below the busiest month seen so far](images/examples/passenger-growth.png)](../examples/passenger-growth.ipynb)

    **[The forest that cannot follow growth](../examples/passenger-growth.ipynb)**

    *Lessons that cut across domains*

    A random forest passes its backtest on airline passengers. The scorecard
    shows it cannot forecast a trend, and that the textbook fix makes it worse
    on almost everything else.

    Data: monthly airline passengers, 1949 to 1960. Runs in about 80 seconds.

-   [![Place of 50 model settings on a backtest against their place the next year; the backtest's winner comes tenth](images/examples/best-of-fifty.png)](../examples/best-of-fifty.ipynb)

    **[You tried 50 models: is the winner real?](../examples/best-of-fifty.ipynb)**

    *Lessons that cut across domains*

    Fifty settings on one backtest, and a winner ahead by 0.2%. Comparing all
    49 rivals with it together shows twenty that cannot be told apart from it.
    Chosen on half of the products, a winner scores about 4% worse on the other
    half. The next year the winner comes tenth. The scorecard gives better
    reasons to choose among the tied.

    Data: monthly patient counts for 114 medical products, 2000 to 2006. Runs in about 40 seconds.

-   [![Year 6 on four products: on three, the ready-made model's forecast goes back to a level the product left two years before; on the fourth it follows a season that a flat forecast cannot](images/examples/ready-made-model.png)](../examples/ready-made-model.ipynb)

    **[Ready-made model or your own? Five products decide](../examples/ready-made-model.ipynb)**

    *Lessons that cut across domains*

    A pretrained model, used as it comes, goes through the same cases, checks
    and scorecard as three tuned forecasters. It is far ahead on generated
    patterns and 22% behind on the backtest average. Each product's score
    shows that five products carry the gap, generated series show when the
    model brings an old level back, and three test years tell a guard from a
    fix that only fixed one year.

    Data: monthly patient counts for 114 medical products, 2000 to 2006, and saved forecasts from Chronos-2. Runs in about 20 seconds.

</div>

## Run an example yourself

The notebooks are in the repository's
[`examples/`](https://github.com/diogoseca/timegym/tree/main/examples) folder, not in the installed package.
From a clone:

```bash
git clone https://github.com/diogoseca/timegym.git
cd timegym
python -m pip install -e '.[examples]'
python -m jupyterlab examples
```

Every example reads a small sample of its data that is committed in the
repository, so it runs offline. Select the Python kernel of the environment
you installed into, and use **Restart Kernel and Run All Cells**.

One example also reads forecasts that a large pretrained model made in
advance. [Saved forecasts](../examples/forecasts/README.md) says what they
are and how to make them again.

From the next release, a notebook also runs on its own, for example in Colab,
after `pip install timegym`. With no `example_data.py` beside it, its first
code cell downloads that file from GitHub, and the loader then downloads the
samples and saved forecasts it needs, all at the tag of the installed TimeGym
release. Each file is downloaded once into `~/.cache/timegym-examples` (or the
folder named by `TIMEGYM_EXAMPLES_CACHE`), and each sample is checked against
its recorded checksum. With TimeGym 1.16.1 you still need a clone.

## The data

Each dataset is public, and its license allows sharing it with credit. Nine
of the 21 also ask that an adapted version be shared under the same license:
seven under the GPL (airline passengers, bank calls, site views, the Southern
Oscillation index, souvenir sales, sunspots and US births) and two under
CC BY-SA 3.0 AU (city temperatures and rain).
[Example data](../examples/data/README.md) lists, for each one, the source,
the license, the credit line, what we changed and the checksums.

The committed samples are small: from a few hundred rows to one year of
half-hours, or a few dozen products.
To work with a whole dataset, ask the loader for it. It downloads the source
once, checks it against the recorded checksum and keeps a copy on your
computer:

```python
from example_data import load

sample = load("store-sales")                  # 30 products, committed in the repository
everything = load("store-sales", full=True)   # every product, downloaded on first use
```
