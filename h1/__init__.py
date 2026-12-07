"""H1 pilot: do uncertainty signals track unreachable answers, or unfamiliar wording?

On facts the model answers correctly in BASE form, compare:
  style rewrites (SPELL, CASUAL)  -> answer still reachable, wording unusual
  obfuscations (NEI, DI, CO)      -> answer may be unreachable, wording fluent
See PREREGISTRATION_H1.md. Pipeline: agent.prep -> h1.make_style -> h1.run (per model) -> h1.analyze
"""
