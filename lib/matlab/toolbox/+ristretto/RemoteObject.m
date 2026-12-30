classdef RemoteObject < handle
%REMOTEOBJECT  An object kept on the server; it can be an argument of further calls.
%   VALUE = PROPERTY(OBJ, NAME) reads one of the properties listed in OBJ.property_names.
    properties (SetAccess = immutable)
        type
        text
        property_names
    end
    properties (SetAccess = immutable, Hidden)
        id
        session
    end
    methods
        function obj = RemoteObject(session, spec)
            obj.session = session;
            obj.id = spec.handle;
            obj.type = spec.type;
            obj.text = spec.text;
            obj.property_names = spec.properties;
        end
        function value = property(obj, name)
            value = obj.session.evaluateContent(struct( ...
                'kind', 'property', 'of', struct('kind', 'object', 'handle', obj.id), 'name', char(name)), {});
        end
        function disp(obj)
            disp(obj.text);
        end
        function delete(obj)
            if ~isempty(obj.session) && isvalid(obj.session)
                obj.session.releaseObject(obj.id);
            end
        end
    end
end
