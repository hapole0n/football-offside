from __future__ import annotations

from dataclasses import dataclass

from offside_analyzer.detector import ObjectDetection


@dataclass
class OffsideResult:
    status: str
    message: str
    attacking_team: str | None
    defending_team: str | None
    attacker: ObjectDetection | None
    second_last_defender: ObjectDetection | None
    ball: ObjectDetection | None
    defender_line_x: float | None
    margin_px: float | None
    ahead_of_ball: bool | None


def analyze_offside_risk(
    players: list[ObjectDetection],
    balls: list[ObjectDetection],
    team_by_id: dict[int, str],
    direction: str,
    attacking_team: str,
    attacker_index: str | int,
    borderline_px: float,
    high_risk_px: float,
) -> OffsideResult:
    if direction not in {"left", "right"}:
        raise ValueError("direction must be 'left' or 'right'")

    if len(players) < 3:
        return _unknown("Too few players detected for offside-line estimation.")
    if not team_by_id:
        return _unknown("Teams were not classified, so defending line cannot be estimated.")

    selected_attacking_team = _select_attacking_team(players, team_by_id, direction, attacking_team)
    if selected_attacking_team is None:
        return _unknown("Could not select attacking team.")

    defending_team = "team_b" if selected_attacking_team == "team_a" else "team_a"
    attackers = [player for player in players if team_by_id.get(player.id) == selected_attacking_team]
    defenders = [player for player in players if team_by_id.get(player.id) == defending_team]

    if not attackers:
        return _unknown("No attacking players found after team classification.")
    if len(defenders) < 2:
        return _unknown("Less than two defenders found, so second-last defender line is unavailable.")

    attacker = _select_attacker(attackers, direction, attacker_index)
    if attacker is None:
        return _unknown(f"Attacker index {attacker_index} was not found in attacking team.")

    second_last_defender = _second_last_defender(defenders, direction)
    defender_line_x = second_last_defender.center[0]
    ball = max(balls, key=lambda item: item.confidence, default=None)

    if direction == "right":
        margin_px = attacker.center[0] - defender_line_x
        ahead_of_ball = None if ball is None else attacker.center[0] > ball.center[0]
    else:
        margin_px = defender_line_x - attacker.center[0]
        ahead_of_ball = None if ball is None else attacker.center[0] < ball.center[0]

    status, message = _status_from_geometry(margin_px, ahead_of_ball, borderline_px, high_risk_px)
    return OffsideResult(
        status=status,
        message=message,
        attacking_team=selected_attacking_team,
        defending_team=defending_team,
        attacker=attacker,
        second_last_defender=second_last_defender,
        ball=ball,
        defender_line_x=defender_line_x,
        margin_px=margin_px,
        ahead_of_ball=ahead_of_ball,
    )


def _unknown(message: str) -> OffsideResult:
    return OffsideResult(
        status="unknown",
        message=message,
        attacking_team=None,
        defending_team=None,
        attacker=None,
        second_last_defender=None,
        ball=None,
        defender_line_x=None,
        margin_px=None,
        ahead_of_ball=None,
    )


def _select_attacking_team(
    players: list[ObjectDetection],
    team_by_id: dict[int, str],
    direction: str,
    requested_team: str,
) -> str | None:
    teams = {team_by_id.get(player.id) for player in players}
    teams.discard(None)
    if requested_team in {"team_a", "team_b"}:
        return requested_team if requested_team in teams else None

    assigned_players = [player for player in players if team_by_id.get(player.id) in {"team_a", "team_b"}]
    if not assigned_players:
        return None
    if direction == "right":
        most_advanced = max(assigned_players, key=lambda player: player.center[0])
    else:
        most_advanced = min(assigned_players, key=lambda player: player.center[0])
    return team_by_id.get(most_advanced.id)


def _select_attacker(
    attackers: list[ObjectDetection],
    direction: str,
    attacker_index: str | int,
) -> ObjectDetection | None:
    if str(attacker_index).lower() != "auto":
        try:
            requested_id = int(attacker_index)
        except ValueError:
            return None
        return next((player for player in attackers if player.id == requested_id), None)

    if direction == "right":
        return max(attackers, key=lambda player: player.center[0])
    return min(attackers, key=lambda player: player.center[0])


def _second_last_defender(defenders: list[ObjectDetection], direction: str) -> ObjectDetection:
    if direction == "right":
        ordered = sorted(defenders, key=lambda player: player.center[0], reverse=True)
    else:
        ordered = sorted(defenders, key=lambda player: player.center[0])
    return ordered[1]


def _status_from_geometry(
    margin_px: float,
    ahead_of_ball: bool | None,
    borderline_px: float,
    high_risk_px: float,
) -> tuple[str, str]:
    if ahead_of_ball is False:
        return "onside", "Attacker is not ahead of the ball."

    ball_note = " Ball was not detected, so the ball-position rule is not verified." if ahead_of_ball is None else ""

    if margin_px > high_risk_px:
        return "high_risk_offside", f"Attacker is clearly beyond the second-last defender.{ball_note}"
    if margin_px > 0:
        return "borderline", f"Attacker is slightly beyond the second-last defender.{ball_note}"
    if abs(margin_px) <= borderline_px:
        return "borderline", f"Attacker is very close to the defensive line.{ball_note}"
    return "onside", f"Attacker is behind the second-last defender.{ball_note}"
