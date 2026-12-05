import os
import hopsworks

from dotenv import load_dotenv

load_dotenv()


def get_feature_store():

    api_key = os.getenv("HOPSWORKS_API_KEY")
    project_name = os.getenv("HOPSWORKS_PROJECT")

    if not api_key or not project_name:
        raise ValueError(
            "Missing HOPSWORKS_API_KEY or HOPSWORKS_PROJECT"
        )

    project = hopsworks.login(
        project=project_name,
        api_key_value=api_key,
        engine="python"
    )

    feature_store = project.get_feature_store()

    return feature_store

print(get_feature_store())