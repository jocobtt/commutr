"""initial

Revision ID: 98019b71c2a6
Revises:
Create Date: 2026-03-15 14:53:31.175020

"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "98019b71c2a6"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    # Create route_history first to break the circular FK dependency.
    # The recommendation_id column references route_recommendations but is added as a plain
    # column here; SQLite does not enforce FK constraints at CREATE TABLE time, and the
    # relationship is enforced at the ORM level.
    op.create_table(
        "route_history",
        sa.Column("id", sa.String(36), nullable=False),
        sa.Column("date", sa.DateTime(), nullable=False),
        sa.Column("origin", sa.String(255), nullable=False),
        sa.Column("destination", sa.String(255), nullable=False),
        sa.Column("route_type", sa.String(50), nullable=False),
        sa.Column("duration_actual", sa.Integer(), nullable=True),
        sa.Column("duration_predicted", sa.Integer(), nullable=False),
        sa.Column("weather_condition", sa.String(100), nullable=True),
        sa.Column("user_rating", sa.Integer(), nullable=True),
        sa.Column("departure_time", sa.DateTime(), nullable=True),
        sa.Column("arrival_time", sa.DateTime(), nullable=True),
        sa.Column("route_details_json", sa.Text(), nullable=True),
        sa.Column("recommendation_id", sa.String(36), nullable=True),
        sa.Column("prediction_error_minutes", sa.Integer(), nullable=True),
        sa.Column("traffic_encountered", sa.String(50), nullable=True),
        sa.Column("metro_delay_minutes", sa.Integer(), nullable=True),
        sa.Column("bus_delay_minutes", sa.Integer(), nullable=True),
        sa.Column("segment_timings_json", sa.Text(), nullable=True),
        sa.Column("tracking_method", sa.String(50), nullable=True),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_route_history_date", "route_history", ["date"])
    op.create_index("ix_route_history_route_type", "route_history", ["route_type"])
    op.create_index("ix_route_history_recommendation_id", "route_history", ["recommendation_id"])

    # Create route_recommendations with a FK back to route_history.
    op.create_table(
        "route_recommendations",
        sa.Column("id", sa.String(36), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("origin", sa.String(255), nullable=False),
        sa.Column("destination", sa.String(255), nullable=False),
        sa.Column("desired_arrival_time", sa.DateTime(), nullable=True),
        sa.Column("recommended_route_type", sa.String(50), nullable=False),
        sa.Column("predicted_duration_minutes", sa.Integer(), nullable=False),
        sa.Column("recommended_departure_time", sa.DateTime(), nullable=True),
        sa.Column("confidence_score", sa.Float(), nullable=True),
        sa.Column("weather_at_recommendation", sa.String(100), nullable=True),
        sa.Column("traffic_level", sa.String(50), nullable=True),
        sa.Column("metro_status_json", sa.Text(), nullable=True),
        sa.Column("alternative_routes_json", sa.Text(), nullable=True),
        sa.Column("llm_reasoning", sa.Text(), nullable=True),
        sa.Column("route_details_json", sa.Text(), nullable=False),
        sa.Column("actual_route_id", sa.String(36), nullable=True),
        sa.Column("was_followed", sa.Boolean(), nullable=True),
        sa.Column("notification_sent_at", sa.DateTime(), nullable=True),
        sa.Column("notification_method", sa.String(50), nullable=True),
        sa.ForeignKeyConstraint(["actual_route_id"], ["route_history.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_route_recommendations_created_at", "route_recommendations", ["created_at"])
    op.create_index(
        "ix_route_recommendations_recommended_route_type",
        "route_recommendations",
        ["recommended_route_type"],
    )
    op.create_index(
        "ix_route_recommendations_actual_route_id",
        "route_recommendations",
        ["actual_route_id"],
    )

    # Create route_feedback with FK to route_history.
    op.create_table(
        "route_feedback",
        sa.Column("id", sa.String(36), nullable=False),
        sa.Column("route_id", sa.String(36), nullable=False),
        sa.Column("delay_cause", sa.String(100), nullable=True),
        sa.Column("would_repeat", sa.Boolean(), nullable=True),
        sa.Column("feedback_type", sa.String(50), nullable=True),
        sa.Column("notes", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["route_id"], ["route_history.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_route_feedback_route_id", "route_feedback", ["route_id"])


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index("ix_route_feedback_route_id", table_name="route_feedback")
    op.drop_table("route_feedback")

    op.drop_index("ix_route_recommendations_actual_route_id", table_name="route_recommendations")
    op.drop_index(
        "ix_route_recommendations_recommended_route_type", table_name="route_recommendations"
    )
    op.drop_index("ix_route_recommendations_created_at", table_name="route_recommendations")
    op.drop_table("route_recommendations")

    op.drop_index("ix_route_history_recommendation_id", table_name="route_history")
    op.drop_index("ix_route_history_route_type", table_name="route_history")
    op.drop_index("ix_route_history_date", table_name="route_history")
    op.drop_table("route_history")
