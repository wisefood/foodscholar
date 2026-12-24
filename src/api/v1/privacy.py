"""Account erasure for FoodScholar's own data (FS-12).

Called by the platform's account deletion (wisefood-api erasure.purge_user),
before the household and its members are deleted, so the member ids are still
known. See services/privacy_service.py for what is erased and what is not.
"""
import logging
from typing import List

from fastapi import APIRouter, Query

import access
from services.privacy_service import erase_user

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/privacy", tags=["Privacy"])


@router.delete("/users/{user_id}")
async def erase_user_data(
    user_id: str,
    member_id: List[str] = Query(
        default=[],
        max_length=50,
        description="Member ids of the user's household (repeat the parameter)",
    ),
):
    """Erase the user's questions, feedback identity, chat sessions and thread memory.

    With identity assertions on, only the user themself or an admin may call
    it: the gateway signs an assertion for the subject being erased (it holds
    the key, also in the background reaper that tears down expired guests).
    Idempotent: a second call erases nothing more and succeeds.
    """
    access.owns_or_admin(user_id)
    if any(len(m) > 255 for m in member_id) or len(user_id) > 255:
        from exceptions import InvalidError

        raise InvalidError(detail="ids are at most 255 characters")
    return await erase_user(user_id, member_id)
