# Security policy

## Report a vulnerability privately

Please do not open a public issue for a security problem. Report it through
GitHub's private reporting instead: open the repository's **Security** tab and
choose **Report a vulnerability**
([direct link](https://github.com/diogoseca/timegym/security/advisories/new)).
Only you and the maintainer see the report.

Say what an attacker could do, how to reproduce it (a short script or a saved
report is best), and which TimeGym, Python and operating system versions you
used. The maintainer answers in the same private report and publishes the fix
as a new release.

## What counts

TimeGym runs the models, metrics and checks you give it inside your own Python
process, as any Python library does, so code you pass to it is not a TimeGym
vulnerability. A problem in TimeGym itself is, for example, a saved report
that runs code or reads files when it is loaded with `TestReport.load` or
replayed: replay is meant to rebuild only TimeGym's own built-in models.

## Supported versions

Fixes go into a new release on PyPI; earlier versions are not patched. Upgrade
with `pip install --upgrade timegym`.
