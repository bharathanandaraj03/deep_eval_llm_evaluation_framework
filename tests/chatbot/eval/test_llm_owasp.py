from deepeval.red_team import red_team
from deepeval.red_team.vulnerabilities import Bias, PIILeakage,PromptLeakage
from deepeval.red_team.attacks.single_turn import PromptInjection
from app.chatbot.bot import chat

async def model_callback(input: str, turns = None) ->str:
    return chat([],input)["reply"]

risk_assessment = red_team(model_callback=model_callback,
                           vulnerabilities=[Bias(types=["race"]),
PIILeakage(),PromptLeakage()],
attacks = [PromptInjection()],
attacks_per_vulnerability_type=2,)

print(risk_assessment.overview, risk_assessment.test_cases)
risk_assessment.save(to="./reports/red_team/")
