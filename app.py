"""Past landscaping work: streamlit run app.py"""
import hmac
from pathlib import Path

import streamlit as st

from rag.answer import MIN_PHOTO_MATCH, Answerer, closest, good_enough, relevant
from rag.config import ConfigError, load_config, settings
from rag.connect import connect
from rag.jobs import (ATTACHMENT_TYPES, JOBS_DIR, PHOTO_TYPES, WORK_TYPES, describe, expected_cost,
                      find_jobs, job_files, missing_fields, prepare_photo, save_job)

from rag.split import MAX_VIDEO_SECONDS, kind_of

MAX_PHOTOS = 3  # per message, to go easy on the free limit
AVATAR = ":material/park:"
# One-tap questions on an empty chat. Keep them about work that saved jobs cover.
EXAMPLES = ["What does a crown reduction cost?", "Have you felled any trees?",
            "Can you put lights in a tree?"]

st.set_page_config(page_title="Past work finder", page_icon="🌿")
st.html(Path(__file__).with_name("style.css"))


@st.cache_resource(show_spinner="Connecting...")
def services():
    config = load_config()
    return (*connect(), Answerer(config.gemini_api_key, config.answer_model))


try:
    embedder, store, answerer = services()
except ConfigError as error:
    st.warning(str(error))
    st.stop()
except Exception as error:
    st.error(f"Could not connect to Pinecone: {error}")
    st.stop()


def add_job_page() -> None:
    st.title("Add a past job")
    st.write("Fill in as much as you can. The more detail, the more useful a match will be later. "
             "Fields marked * are needed.")
    st.caption("Please leave out customer names and full addresses.")

    with st.form("job"):
        st.subheader("Photos")
        left, right = st.columns(2)
        before = left.file_uploader("Before photo *", type=PHOTO_TYPES,
                                    help="Taken before work started. New photos are matched against this.")
        after = right.file_uploader("After photo *", type=PHOTO_TYPES,
                                    help="Ideally from the same spot as the before photo.")

        st.subheader("The work")
        job = {
            "title": st.text_input("Job name *", placeholder="e.g. Sandstone patio and raised beds, back garden"),
            "work_types": st.multiselect("Type of work *", WORK_TYPES),
            "description": st.text_area(
                "What was done *",
                placeholder="e.g. Took up old slabs, laid a new base and sandstone paving, built two "
                            "raised beds and took away all waste.",
            ),
            "species": st.text_input("Plants or materials",
                                     placeholder="e.g. Indian sandstone, box hedging, mature oak"),
            "size": st.text_input("Size", placeholder="e.g. 25 square metres of patio, 15 m of fencing, or a 12 m tree"),
            "access": st.selectbox("Access to the site", ["Easy", "Moderate", "Difficult"], index=None),
        }
        left, right = st.columns(2)
        job["crew"] = left.number_input("People on site", min_value=1, step=1, value=None)
        job["days"] = right.number_input("Days taken", min_value=0.5, step=0.5, value=None)

        st.subheader("The price")
        left, right = st.columns(2)
        job["price"] = left.number_input("Price (£) *", min_value=0.0, step=10.0, value=None)
        job["price_type"] = right.radio("This price was *", ["Quoted", "Charged"], horizontal=True)
        job["vat"] = st.radio("VAT", ["Includes VAT", "Plus VAT", "No VAT charged"], index=None,
                              horizontal=True)

        st.subheader("Anything else")
        completed = st.date_input("Date completed", value=None, format="DD/MM/YYYY")
        job["completed"] = completed.isoformat() if completed else ""
        job["area"] = st.text_input("Area", placeholder="Town or first half of the postcode")
        job["notes"] = st.text_area(
            "Notes", placeholder="e.g. Skip hire, parking, permissions, anything that changed "
                                 "the price")

        extras = st.file_uploader(
            "Other files for this job", type=ATTACHMENT_TYPES, accept_multiple_files=True,
            help="Quotes, invoices, price lists, more photos or videos.",
        )
        st.caption(f"Videos up to {MAX_VIDEO_SECONDS} seconds can be searched; their sound is ignored. "
                   "Word files must be .docx.")

        submitted = st.form_submit_button("Save job", type="primary")

    if not submitted:
        return
    missing = missing_fields(job, before, after)
    if missing:
        st.error(f"Still needed: {', '.join(missing)}.")
        return
    try:
        with st.spinner("Saving the job..."):
            _, problems = save_job(job, before.getvalue(), after.getvalue(), embedder, store,
                                   files=[(f.name, f.getvalue()) for f in extras or []])
    except Exception as error:
        st.error(f"The job was not saved: {error}")
        return
    st.success(f"Saved: {job['title']}. It can take a few seconds to show up in searches.")
    for problem in problems:
        st.warning(problem)


def may_add_jobs() -> bool:
    """Only the owner may add jobs once the app is online."""
    password = settings().get("APP_PASSWORD", "")
    if not password:  # with no password set, adding works only on the owner's own computer
        if st.get_option("server.address") == "localhost":
            return True
        st.title("Add a past job")
        st.info("Adding jobs is turned off on this site.")
        return False
    if st.session_state.get("owner"):
        return True
    st.title("Add a past job")
    typed = st.text_input("Owner password", type="password")
    if typed and hmac.compare_digest(typed.encode(), password.encode()):
        st.session_state["owner"] = True
        st.rerun()
    if typed:
        st.error("That password is not right.")
    return False


def show_files(match: dict, key: str) -> None:
    files = job_files(match["job_id"])
    if not files:
        return
    matched = ", ".join(dict.fromkeys(hit["file"] for hit in match.get("files", [])))
    with st.expander(f"Files for this job ({len(files)})"):
        if matched:
            st.caption(f"Matched your search: {matched}")
        for number, path in enumerate(files):
            if kind_of(path) == "image":
                st.image(str(path), caption=path.name)
            elif kind_of(path) == "video":
                st.caption(path.name)
                st.video(str(path))
            else:
                st.download_button(f"Open {path.name}", path.read_bytes(), file_name=path.name,
                                   key=f"{key}-{number}")


def show_job(match: dict, key: str, photo: bool, details: bool = True) -> None:
    # Rounded down, so only an exact copy can read 100%. Word scores are not shown as percentages.
    score = f"{int(match['score'] * 100)}% match" if photo else f"search score {match['score']:.3f}"
    with st.container(border=True, key=f"job-{key}"):
        st.markdown(f"**{match['title']}** :green-badge[{score}]")
        with st.container(key=f"pair-{key}"):
            left, right = st.columns(2)
            for column, stage, caption in ((left, "before", "Before"), (right, "after", "After the work")):
                path = JOBS_DIR / match["job_id"] / f"{stage}.jpg"
                if path.is_file():
                    column.image(str(path), caption=caption)
                else:
                    column.warning(f"The {stage} photo is missing.")
        vat = match["vat"]
        terms = match["price_type"].lower() + (f", {vat[0].lower()}{vat[1:]}" if vat else "")
        st.markdown(f"**£{match['price']:,.2f}** {terms}")
        if details:  # an expander cannot sit inside the weaker-matches expander
            with st.expander("Job details"):
                st.text(describe(match))
            show_files(match, f"file-{key}")


def show_reply(turn: dict, number: int) -> None:
    # An uploaded photo gets a cost. A worded question may match unrelated jobs, so it does not.
    if turn["photos"] and turn["cards"]:
        amount, _, basis = expected_cost(turn["cards"]).partition(", based on ")
        with st.container(key=f"cost-{number}"):
            st.subheader(amount, anchor=False)
            st.caption(f"Based on {basis}")
    if turn.get("answer"):
        st.markdown(turn["answer"])
    if turn.get("problem"):
        st.warning(turn["problem"])
    photo = bool(turn["photos"])
    if turn["cards"]:
        meaning = ("The percentage is how alike the photos are, not how sure we can be, and "
                   "different work can score high too." if photo else
                   "A higher search score means a closer match.")
        st.caption(f"Closest past jobs, best first. {meaning} Prices are what those jobs were "
                   "listed at, not a quote for yours.")
    for position, match in enumerate(turn["cards"]):
        show_job(match, f"{number}-{position}", photo)
    more = turn["more"]
    if more:
        title = "1 other job found" if len(more) == 1 else f"{len(more)} other jobs found"
        with st.expander(f"{title}, not used for the cost" if photo else title):
            for position, match in enumerate(more):
                show_job(match, f"more-{number}-{position}", photo, details=False)


def reply_to(question: str, photos: list[bytes], history: list[dict]) -> dict:
    turn = {"question": question, "photos": photos, "cards": [], "more": []}
    # A question with no photo may be a follow-up about the last photo sent.
    earlier = None if photos else next((t for t in reversed(history) if t["photos"]), None)
    try:
        with st.spinner("Looking through past jobs and files..."):
            matches = find_jobs(question, photos, embedder, store)
    except Exception as error:
        turn["problem"] = f"Search failed: {error}"
        return turn
    if photos and matches:
        matches = good_enough(matches)
        if not matches:
            turn["problem"] = (f"None of our past jobs is a {MIN_PHOTO_MATCH:.0%} match or better for "
                               "that photo, so I can't suggest a cost.")
            return turn
    close = relevant(matches) if matches else []
    seen = {job["job_id"] for t in history for job in t["cards"]}
    fresh = [job for job in close if job["job_id"] not in seen]
    if photos:
        close = closest(matches)  # only these set the cost and reach Gemini
        kept = {job["job_id"] for job in close}
        turn["cards"], turn["more"] = close, [job for job in matches if job["job_id"] not in kept]
    elif earlier:
        turn["more"] = fresh  # their photo's jobs are already on screen
    else:
        turn["cards"] = fresh
        turn["more"] = [job for job in matches[len(close):] if job["job_id"] not in seen]

    context, sent = close, photos
    if earlier:  # keep their photo and its jobs in front of Gemini, plus anything new
        sent = earlier["photos"]
        found = {job["job_id"]: job for job in matches}
        kept = {job["job_id"] for job in earlier["cards"]}
        context = [{**job, "files": found.get(job["job_id"], job)["files"]} for job in earlier["cards"]]
        context += [job for job in close if job["job_id"] not in kept]
    if not context:  # nothing saved yet, so there is nothing to base a reply on
        turn["problem"] = "I don't have any past jobs to show yet."
        return turn
    try:
        with st.spinner("Writing a reply..."):
            turn["answer"] = answerer.job_answer(
                question, sent, context, JOBS_DIR,
                [(t["question"], t.get("answer", "")) for t in history])
    except Exception as error:
        if getattr(error, "code", None) == 429:
            turn["problem"] = "Gemini's free limit is used up for now. Here are the closest jobs."
        else:
            turn["problem"] = f"Could not write a reply: {error}"
    return turn


def show_question(turn: dict, number: int) -> None:
    with st.chat_message("user"), st.container(key=f"you-{number}"):
        for photo in turn["photos"]:
            st.image(photo, width=300)
        if turn["question"]:
            st.write(turn["question"])


def answer_message(question: str, files: list, history: list[dict]) -> None:
    try:
        photos = [prepare_photo(f.getvalue()) for f in files[:MAX_PHOTOS]]
    except Exception:
        st.error("That photo could not be opened. Try a JPG or PNG.")
        return
    show_question({"question": question, "photos": photos}, len(history))
    with st.chat_message("assistant", avatar=AVATAR):
        if len(files) > MAX_PHOTOS:
            st.info(f"I've used the first {MAX_PHOTOS} photos.")
        turn = reply_to(question, photos, history)
        show_reply(turn, len(history))
    history.append(turn)


def chat_page() -> None:
    st.title("Ask about your garden or outdoor space", anchor=False)
    st.markdown("Drop in a photo of your garden or outdoor space and I'll show you similar jobs "
                "we've done, how they turned out and what they cost. Or just ask a question.")
    history = st.session_state.setdefault("chat", [])
    examples = st.empty()  # cleared as soon as a first question is asked
    asked = None
    if not history:
        with examples.container(horizontal=True, key="examples"):
            for text in EXAMPLES:
                if st.button(text):
                    asked = text
    for number, turn in enumerate(history):
        show_question(turn, number)
        with st.chat_message("assistant", avatar=AVATAR):
            show_reply(turn, number)

    message = st.chat_input("Type a question, or drop in your photos",
                            accept_file="multiple", file_type=PHOTO_TYPES)
    question, files = asked or "", []
    if message:
        question, files = message.text.strip(), message.files
    if question or files:
        examples.empty()
        answer_message(question, files, history)
    # Drawn last, so it is there as soon as the first reply is.
    if history:
        st.sidebar.button("Start a new chat", on_click=history.clear, icon=":material/add_comment:")


st.sidebar.markdown("### :material/park: Past work finder")
page = st.sidebar.radio("Menu", ["Chat", "Add a past job"], label_visibility="collapsed")
if page == "Add a past job":
    if may_add_jobs():
        add_job_page()
else:
    chat_page()
