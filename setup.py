from setuptools import setup

setup(
    name='retro_planner',
    version='0.0',
    packages=[
        'retro_planner',
        'retro_planner.agent_tools',
        'retro_planner.local_database',
    ],
    include_package_data=True,
    package_data={'retro_planner': ['data/*.db']},
)
